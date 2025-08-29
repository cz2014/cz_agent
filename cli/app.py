"""
Main CLI application for cz_agent.
"""
import asyncio
from pathlib import Path
from datetime import datetime
from typing import Optional
import click
from rich.console import Console
from rich.prompt import Prompt
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from agent.graph import create_agent_graph


class CLIApp:
    """Minimal CLI application - pure UI layer."""
    
    def __init__(self, workspace: str = "./workspace", session_id: Optional[str] = None, enable_debug: bool = False):
        # Direct attributes - no context object
        self.workspace = Path(workspace).resolve()
        self.session_id = session_id or f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.console = Console()
        
        # Setup workspace directories
        self.workspace.mkdir(parents=True, exist_ok=True)
        for subdir in ["inputs", "outputs", "scripts", "figures", "manifests"]:
            (self.workspace / subdir).mkdir(exist_ok=True)
        
        # Create agent graph with debug setting
        try:
            self.agent_graph = create_agent_graph(enable_debug_stream=enable_debug)
        except Exception as e:
            self.console.print(f"[red]Error setting up agent: {e}[/red]")
            self.agent_graph = None
    
    def print_banner(self) -> None:
        """Print application banner."""
        banner = Text("cz_agent", style="bold blue")
        banner.append("\nSingle-agent CLI for Quantum ESPRESSO calculations", style="dim")
        
        panel = Panel(banner, title="Welcome", border_style="blue")
        self.console.print(panel)
        self.console.print()
    
    def print_status(self) -> None:
        """Print current status."""
        status_text = Text()
        
        # Session info
        status_text.append(f"Session: {self.session_id}\n", style="bold")
        status_text.append(f"Workspace: {self.workspace}\n")
        status_text.append(f"Log File: {self.workspace}/session.log\n", style="dim")
        
        # Agent status
        if self.agent_graph:
            status_text.append("Agent: Ready ✓", style="green")
        else:
            status_text.append("Agent: Not available ✗", style="red")
        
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
                    session_id=self.session_id,
                    workspace=str(self.workspace)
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
        if not self.agent_graph:
            self.console.print("[red]Agent not available for resume.[/red]")
            return
            
        try:
            with self.console.status("[dim]Resuming...[/dim]", spinner="dots"):
                result = await self.agent_graph.resume_from_interrupt(
                    resume_data=resume_data,
                    session_id=self.session_id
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
    
    async def run(self) -> None:
        """Run interactive CLI loop."""
        self.console.clear()
        self.print_banner()
        self.print_help()
        
        while True:
            try:
                user_input = Prompt.ask("[bold blue]cz_agent[/bold blue]")
                
                if self.handle_command(user_input):
                    if user_input.strip().lower() in ["quit", "exit", "q"]:
                        break
                    continue
                
                await self.process_user_input(user_input)
                
            except KeyboardInterrupt:
                self.console.print("\n[dim]Use 'quit' to exit.[/dim]")
            except EOFError:
                break


@click.command()
@click.option("--workspace", "-w", default="./workspace", help="Workspace directory")
@click.option("--session-id", "-s", default=None, help="Session ID")
def main(
    workspace: str = "./workspace",
    session_id: Optional[str] = None
) -> None:
    """cz_agent: Single-agent CLI for Quantum ESPRESSO calculations."""
    
    # Direct instantiation - no context
    app = CLIApp(workspace, session_id)
    
    try:
        asyncio.run(app.run())
    except KeyboardInterrupt:
        pass  # Clean exit on Ctrl+C


if __name__ == "__main__":
    main()