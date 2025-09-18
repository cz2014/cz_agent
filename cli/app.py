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
from agent.graph import create_agent_graph
from agent.state import decode_artifact


class CLIApp:
    """Minimal CLI application - pure UI layer."""
    
    def __init__(self, workspace: str = "./workspace", session_id: Optional[str] = None,
                 db_path: str = "./agent_state.db"):
        # Direct attributes - no context object
        self.workspace = Path(workspace).resolve()
        self.session_id = session_id or f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.console = Console()
        self.db_path = db_path

        # Setup workspace directory (flat structure - LLM decides organization via tools)
        self.workspace.mkdir(parents=True, exist_ok=True)

        # Set workspace environment variable for tool validation
        import os
        os.environ['AGENT_WORKSPACE'] = str(self.workspace)

        # Create agent graph with database path
        try:
            self.agent_graph = create_agent_graph(db_path=db_path)
        except Exception as e:
            self.console.print(f"[red]Error setting up agent: {e}[/red]")
            self.agent_graph = None
    
    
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
                interrupt_data = result["__interrupt__"]
                interrupt_payload = None
                
                if isinstance(interrupt_data, list) and len(interrupt_data) > 0:
                    # Check if it's an interrupt object with .value or direct dict
                    first_item = interrupt_data[0]
                    interrupt_payload = first_item.value if hasattr(first_item, 'value') else first_item
                elif isinstance(interrupt_data, dict):
                    # Direct dict payload
                    interrupt_payload = interrupt_data
                
                if interrupt_payload:
                    await self._handle_interrupt(interrupt_payload)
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
                self.console.print("[bold]Generated files:[/bold]")
                for artifact in result["artifacts"]:
                    type_, path = decode_artifact(artifact)
                    self.console.print(f"  • {path}", style="dim")
            
            self.console.print()
            
        except Exception as e:
            self.console.print(f"[red]Processing error: {e}[/red]")
    
    async def _handle_interrupt(self, payload: dict) -> None:
        """Handle both phase transition and tool approval interrupts."""
        # Check interrupt type and set display parameters
        interrupt_type = payload.get("type", "phase_transition")
        
        if interrupt_type == "tool_approval":
            # Tool approval parameters
            ui_response = payload.get("ui_response", "")
            summary = payload.get("summary", "")
            title = f"🔧 {summary}"
            border_style = "yellow"
            prompt_label = "Your choice"
            options_header = "\n[green]Enter[/green] - Approve and execute\n[yellow]Text[/yellow] - Provide feedback to refine\n[cyan]q[/cyan] - More options\n"
        else:
            # Phase transition parameters
            current_phase = payload.get("current_phase", "")
            next_phase = payload.get("next_phase", "")
            summary = payload.get("summary", "")
            ui_response = payload.get("ui_response", "")
            prompt_label = f"[bold blue]{current_phase}[/bold blue]"
            
            # Display the full plan/output first if available
            if ui_response:
                response_md = Markdown(ui_response)
                self.console.print(Panel(response_md, title=f"Agent ({current_phase})", border_style="green"))
                self.console.print()  # Add spacing
            
            # Setup phase transition specific display
            title = f"Phase Complete: {current_phase}"
            border_style = "cyan"
            options_text = (
                f"[bold]Phase: {current_phase}[/bold]\n\n"
                f"{summary}\n\n"
                f"[bold]Options:[/bold]\n"
                f"• Press [green]Enter[/green] to proceed to {next_phase}\n"
                f"• Enter text to provide feedback and stay in {current_phase}\n"
                f"• Type [yellow]'q'[/yellow] for more options"
            )
            ui_response = options_text  # Override for consistent display
            options_header = ""  # Options already in panel for phase transitions
        
        # Display main panel (tool approval or phase transition options)
        if interrupt_type == "tool_approval" or not payload.get("ui_response"):
            self.console.print(Panel(ui_response, title=title, border_style=border_style))
        
        # Show options for tool approval
        if options_header:
            self.console.print(options_header)
        
        # Get user input
        user_input = Prompt.ask(prompt_label)
        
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
                # Re-display the original menu
                context_name = "tool approval" if interrupt_type == "tool_approval" else f"{payload.get('current_phase', 'phase')} phase"
                self.console.print(f"\n[dim]Returning to {context_name} options...[/dim]")
                # Recursively call the handler to show the menu again
                await self._handle_interrupt(payload)
        else:  # Text entered - feedback for refinement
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
                interrupt_data = result["__interrupt__"]
                interrupt_payload = None
                
                if isinstance(interrupt_data, list) and len(interrupt_data) > 0:
                    # Check if it's an interrupt object with .value or direct dict
                    first_item = interrupt_data[0]
                    interrupt_payload = first_item.value if hasattr(first_item, 'value') else first_item
                elif isinstance(interrupt_data, dict):
                    # Direct dict payload
                    interrupt_payload = interrupt_data
                
                if interrupt_payload:
                    await self._handle_interrupt(interrupt_payload)
            else:
                # Display final response
                if result.get("response"):
                    response_md = Markdown(result["response"])
                    self.console.print(Panel(response_md, title=f"Agent ({result.get('phase', 'Unknown')})", border_style="green"))
                
                # Show artifacts
                if result.get("artifacts"):
                    self.console.print("[bold]Generated files:[/bold]")
                    for artifact in result["artifacts"]:
                        type_, path = decode_artifact(artifact)
                        self.console.print(f"  • {path}", style="dim")
                
                self.console.print()
                
        except Exception as e:
            self.console.print(f"[red]Resume error: {e}[/red]")
    
    
    async def run(self) -> None:
        """Run interactive CLI loop."""
        try:
            while True:
                try:
                    user_input = Prompt.ask("[bold blue]cz_agent[/bold blue]")

                    # Simple exit check
                    if user_input.strip().lower() in ["quit", "exit", "q"]:
                        self.console.print("[dim]Goodbye![/dim]")
                        break

                    await self.process_user_input(user_input)

                except KeyboardInterrupt:
                    self.console.print("\n[dim]Use 'quit' to exit or Ctrl+C again.[/dim]")
                except EOFError:
                    break
        finally:
            # Clean shutdown of async resources
            if self.agent_graph:
                await self.agent_graph.aclose()


@click.command()
@click.option("--workspace", "-w", default="./workspace", help="Workspace directory")
@click.option("--session-id", "-s", default=None, help="Session ID")
@click.option("--db-path", "-d", default="./agent_state.db",
              help="Database path for checkpoints (use 'in_memory' for RAM-only)")
def main(
    workspace: str = "./workspace",
    session_id: Optional[str] = None,
    db_path: str = "./agent_state.db"
) -> None:
    """cz_agent: Single-agent CLI for Quantum ESPRESSO calculations."""

    # Direct instantiation - no context
    app = CLIApp(workspace, session_id, db_path)
    
    try:
        asyncio.run(app.run())
    except KeyboardInterrupt:
        pass  # Clean exit on Ctrl+C


if __name__ == "__main__":
    main()