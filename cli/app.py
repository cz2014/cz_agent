"""
Main CLI application for cz_agent.
"""
import asyncio
import sys
from typing import Optional
import click
from rich.console import Console
from rich.prompt import Prompt
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from .context import create_context, CLIContext
from agent.graph import create_agent_graph


class CLIApp:
    """Main CLI application."""
    
    def __init__(self, context: CLIContext):
        self.context = context
        self.console = Console()
        self.agent_graph = None
        self._setup_agent()
    
    def _setup_agent(self) -> None:
        """Setup the agent graph."""
        try:
            llm_provider = self.context.get("llm_provider", "gemini")
            llm_config_path = self.context.get_llm_config_path()
            
            self.agent_graph = create_agent_graph(llm_provider, llm_config_path)
            
        except Exception as e:
            self.console.print(f"[red]Error setting up agent: {e}[/red]")
            self.agent_graph = None
    
    def print_banner(self) -> None:
        """Print application banner."""
        banner = Text("cz_agent", style="bold blue")
        banner.append("\nSingle-agent CLI for Quantum ESPRESSO calculations", style="dim")
        
        panel = Panel(
            banner,
            title="Welcome",
            border_style="blue"
        )
        
        self.console.print(panel)
        self.console.print()
    
    def print_status(self) -> None:
        """Print current status."""
        status_text = Text()
        
        # Session info
        status_text.append(f"Session: {self.context.session_id}\n", style="bold")
        status_text.append(f"Workspace: {self.context.workspace}\n")
        status_text.append(f"Log File: {self.context.workspace}/session.log\n", style="dim")
        
        # LLM status
        provider = self.context.get("llm_provider", "gemini")
        is_configured = self.context.is_llm_configured()
        
        status_text.append(f"LLM Provider: {provider}")
        if is_configured:
            status_text.append(" ✓", style="green")
        else:
            status_text.append(" ✗ (not configured)", style="red")
        status_text.append("\n")
        
        # Agent status
        if self.agent_graph:
            status_text.append("Agent: Ready ✓", style="green")
        else:
            status_text.append("Agent: Error ✗", style="red")
        
        panel = Panel(status_text, title="Status", border_style="dim")
        self.console.print(panel)
        self.console.print()
    
    def print_help(self) -> None:
        """Print help information."""
        help_text = """
**Available Commands:**

• `status` - Show current status
• `help` - Show this help
• `quit` / `exit` - Exit the application
• `clear` - Clear the screen

**Natural Language Interface:**

You can describe your calculation needs in plain English:

• "SCF calculation for MoS2 monolayer"
• "Relax the structure with PBE functional"
• "Generate inputs for bilayer scan"
• "Parse the results and create plots"

**Workflow Phases:**

• **PLAN** - Define calculation requirements and get approval
• **PREPARE** - Generate QE inputs and SLURM scripts
• **POSTRUN** - Parse results and create visualizations
• **ARCHIVE** - Clean up and summarize session

Type your request or command below.
        """
        
        self.console.print(Markdown(help_text))
        self.console.print()
    
    async def process_user_input(self, user_input: str) -> None:
        """Process user input through the agent."""
        if not self.agent_graph:
            self.console.print("[red]Agent not available. Check configuration.[/red]")
            return
        
        try:
            # Show processing indicator
            with self.console.status("[dim]Processing...[/dim]", spinner="dots"):
                result = await self.agent_graph.process_user_input(
                    user_input=user_input,
                    session_id=self.context.session_id,
                    workspace=str(self.context.workspace)
                )
            
            # Check for interrupts first
            if result.get("__interrupt__"):
                await self._handle_interrupt(result["__interrupt__"])
                return
            
            # Display response
            if result.get("response"):
                response_md = Markdown(result["response"])
                self.console.print(Panel(response_md, title=f"Agent ({result.get('phase', 'Unknown')})", border_style="green"))
            
            # Show any errors
            if result.get("errors"):
                for error in result["errors"]:
                    self.console.print(f"[red]Error: {error}[/red]")
            
            # Show artifacts if any
            if result.get("artifacts"):
                artifacts_text = Text("Generated files:\n", style="bold")
                for artifact in result["artifacts"]:
                    artifacts_text.append(f"  • {artifact}\n", style="dim")
                self.console.print(artifacts_text)
            
            self.console.print()
            
        except Exception as e:
            self.console.print(f"[red]Processing error: {e}[/red]")
    
    async def _handle_interrupt(self, interrupt_data: list) -> None:
        """Handle interrupt from the graph."""
        if not interrupt_data:
            return
        
        # Get the interrupt payload
        interrupt_payload = interrupt_data[0]["value"]
        interrupt_type = interrupt_payload.get("type")
        
        if interrupt_type == "await_hpc":
            await self._handle_hpc_wait_interrupt(interrupt_payload)
        else:
            self.console.print(f"[yellow]Unknown interrupt type: {interrupt_type}[/yellow]")
    
    async def _handle_hpc_wait_interrupt(self, payload: dict) -> None:
        """Handle HPC wait interrupt."""
        print(payload["message"])
        print(f"Outputs will be in: {payload['outputs_dir']}")
        print("\nPress Enter when jobs are complete...")
        input()
        
        # Resume to POSTRUN
        await self._resume_with_data({"status": "complete"})
    
    async def _resume_with_data(self, resume_data: dict) -> None:
        """Resume graph with provided data."""
        try:
            with self.console.status("[dim]Resuming...[/dim]", spinner="dots"):
                result = await self.agent_graph.resume_from_interrupt(
                    resume_data=resume_data,
                    session_id=self.context.session_id
                )
            
            # Handle the resume result (might contain another interrupt)
            if result.get("__interrupt__"):
                await self._handle_interrupt(result["__interrupt__"])
            else:
                # Display final response
                if result.get("response"):
                    response_md = Markdown(result["response"])
                    self.console.print(Panel(response_md, title=f"Agent ({result.get('phase', 'Unknown')})", border_style="green"))
                
                # Show artifacts
                if result.get("artifacts"):
                    artifacts_text = Text("Generated files:\n", style="bold")
                    for artifact in result["artifacts"]:
                        artifacts_text.append(f"  • {artifact}\n", style="dim")
                    self.console.print(artifacts_text)
                
                self.console.print()
                
        except Exception as e:
            self.console.print(f"[red]Resume error: {e}[/red]")
    
    def handle_command(self, user_input: str) -> bool:
        """Handle special commands. Returns True if command was handled."""
        command = user_input.strip().lower()
        
        if command in ["quit", "exit", "q"]:
            self.console.print("[dim]Goodbye![/dim]")
            return True
        elif command == "status":
            self.print_status()
            return True
        elif command == "help":
            self.print_help()
            return True
        elif command == "clear":
            self.console.clear()
            self.print_banner()
            return True
        
        return False
    
    async def run_interactive(self) -> None:
        """Run interactive CLI loop."""
        self.console.clear()
        self.print_banner()
        
        # Check if LLM is configured
        if not self.context.is_llm_configured():
            self.console.print("[yellow]Warning: LLM provider not configured. Set API keys in environment or config.[/yellow]")
            self.console.print()
        
        self.print_help()
        
        while True:
            try:
                # Get user input (allow empty input for approval)
                user_input = Prompt.ask("[bold blue]cz_agent[/bold blue]")
                
                # Handle special commands
                if self.handle_command(user_input):
                    if user_input.strip().lower() in ["quit", "exit", "q"]:
                        break
                    continue
                
                # Process through agent
                await self.process_user_input(user_input)
                
            except KeyboardInterrupt:
                self.console.print("\n[dim]Use 'quit' to exit.[/dim]")
            except EOFError:
                break
    
    async def run_single_command(self, command: str) -> None:
        """Run a single command and exit."""
        await self.process_user_input(command)


@click.command()
@click.option("--workspace", "-w", default=None, help="Workspace directory")
@click.option("--session-id", "-s", default=None, help="Session ID")
@click.option("--llm-provider", "-l", default=None, help="LLM provider (gemini/deepseek/local)")
@click.option("--command", "-c", default=None, help="Single command to run")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
def main(
    workspace: Optional[str] = None,
    session_id: Optional[str] = None,
    llm_provider: Optional[str] = None,
    command: Optional[str] = None,
    verbose: bool = False
) -> None:
    """cz_agent: Single-agent CLI for Quantum ESPRESSO calculations."""
    
    # Create context
    context_kwargs = {}
    if llm_provider:
        context_kwargs["llm_provider"] = llm_provider
    if verbose:
        context_kwargs["verbose"] = True
    
    context = create_context(workspace, session_id, **context_kwargs)
    
    # Create and run app
    app = CLIApp(context)
    
    try:
        if command:
            # Run single command
            asyncio.run(app.run_single_command(command))
        else:
            # Run interactive loop
            asyncio.run(app.run_interactive())
    except KeyboardInterrupt:
        pass  # Clean exit on Ctrl+C


if __name__ == "__main__":
    main()