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
    
    def __init__(self, workspace: str = "./workspace", session_id: Optional[str] = None):
        # Direct attributes - no context object
        self.workspace = Path(workspace).resolve()
        self.session_id = session_id or f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.console = Console()
        
        # Setup workspace directory (flat structure - LLM decides organization via tools)
        self.workspace.mkdir(parents=True, exist_ok=True)
        
        # Set workspace environment variable for tool validation
        import os
        os.environ['AGENT_WORKSPACE'] = str(self.workspace)
        
        # Create agent graph
        try:
            self.agent_graph = create_agent_graph()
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
                interrupt_payload = result["__interrupt__"][0].value
                await self._handle_phase_transition_interrupt(interrupt_payload)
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
    
    async def _handle_phase_transition_interrupt(self, payload: dict) -> None:
        """Handle unified phase transition interrupt."""
        from rich.prompt import Prompt
        from rich.panel import Panel
        
        # Check interrupt type and dispatch accordingly
        interrupt_type = payload.get("type", "phase_transition")
        
        if interrupt_type == "tool_approval":
            # Handle tool approval interrupts
            await self._handle_tool_approval_interrupt(payload)
            return
        
        # Normal phase transition handling
        current_phase = payload.get("current_phase", "")
        next_phase = payload.get("next_phase", "")
        summary = payload.get("summary", "")
        ui_response = payload.get("ui_response", "")
        
        # Display the full plan/output first if available
        if ui_response:
            # Show the complete plan with questions
            response_md = Markdown(ui_response)
            self.console.print(Panel(response_md, title=f"Agent ({current_phase})", border_style="green"))
            self.console.print()  # Add spacing
        
        # Display phase summary and options
        options_text = (
            f"[bold]Phase: {current_phase}[/bold]\n\n"
            f"{summary}\n\n"
            f"[bold]Options:[/bold]\n"
            f"• Press [green]Enter[/green] to proceed to {next_phase}\n"
            f"• Enter text to provide feedback and stay in {current_phase}\n"
            f"• Type [yellow]'q'[/yellow] for more options"
        )
        
        self.console.print(Panel(
            options_text,
            title=f"Phase Complete: {current_phase}",
            border_style="cyan"
        ))
        
        # Get user input
        user_input = Prompt.ask(f"[bold blue]{current_phase}[/bold blue]")
        
        if user_input == "":  # Enter pressed
            await self._resume_with_data({"action": "proceed"})
        elif user_input.lower() == "q":  # q typed - show more options
            # Display submenu options
            self.console.print("\n[bold]More Options:[/bold]")
            self.console.print("• Type [red]'q'[/red] to quit the application")
            self.console.print("• Type [cyan]'r'[/cyan] to return to PLAN phase")
            self.console.print("• Press [green]Enter[/green] to go back")
            
            option = Prompt.ask("[bold]Choose option[/bold]")
            
            if option.lower() == "q":  # Really quit
                await self._resume_with_data({"action": "quit"})
            elif option.lower() == "r":  # Return to PLAN
                await self._resume_with_data({"action": "return_to_plan"})
            else:  # Enter or any other input - go back to previous menu
                # Re-display the original phase transition menu
                self.console.print(f"\n[dim]Returning to {current_phase} phase options...[/dim]")
                # Recursively call the handler to show the menu again
                await self._handle_phase_transition_interrupt(payload)
        else:  # Text entered - feedback for refinement
            await self._resume_with_data({
                "action": "refine",
                "feedback": user_input
            })
    
    async def _handle_tool_approval_interrupt(self, payload: dict) -> None:
        """Handle tool approval interrupts."""
        from rich.prompt import Prompt
        from rich.panel import Panel
        
        # Get approval details
        ui_response = payload.get("ui_response", "")
        summary = payload.get("summary", "")
        
        # Display proposed tools
        self.console.print(Panel(
            ui_response,
            title=f"🔧 {summary}",
            border_style="yellow"
        ))
        
        # Show options
        self.console.print("\n[green]Enter[/green] - Approve and execute")
        self.console.print("[yellow]Text[/yellow] - Provide feedback to refine")
        self.console.print("[cyan]q[/cyan] - More options\n")
        
        # Use sync Prompt.ask (not ask_async) for compatibility
        user_input = Prompt.ask("Your choice")
        
        if not user_input or user_input == "":
            # Approve
            await self._resume_with_data({"action": "proceed"})
        elif user_input.lower() == "q":
            # Show more options submenu
            self.console.print("\n[bold]More Options:[/bold]")
            self.console.print("• Type [red]'q'[/red] to quit the application")
            self.console.print("• Type [cyan]'r'[/cyan] to return to PLAN phase")
            self.console.print("• Press [green]Enter[/green] to go back")
            
            option = Prompt.ask("[bold]Choose option[/bold]")
            
            if option.lower() == "q":  # Really quit
                await self._resume_with_data({"action": "quit"})
            elif option.lower() == "r":  # Return to PLAN
                await self._resume_with_data({"action": "return_to_plan"})
            else:  # Enter or any other input - go back to previous menu
                # Re-display the tool approval menu
                self.console.print(f"\n[dim]Returning to tool approval options...[/dim]")
                # Recursively call the handler to show the menu again
                await self._handle_tool_approval_interrupt(payload)
        else:
            # Feedback for refinement
            await self._resume_with_data({
                "action": "refine",
                "feedback": user_input
            })
    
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
                interrupt_payload = result["__interrupt__"][0].value
                await self._handle_phase_transition_interrupt(interrupt_payload)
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