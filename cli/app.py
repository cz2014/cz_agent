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
            # Load config to get default provider
            from agent.llm_factory import load_config
            config = load_config()
            llm_provider = config.get('default_provider', 'gemini')

            self.agent_graph = create_agent_graph(llm_provider=llm_provider, db_path=db_path)
        except Exception as e:
            self.console.print(f"[red]Error setting up agent: {e}[/red]")
            self.agent_graph = None

    async def process_turn(self, user_input: str = None, resume_data: dict = None) -> None:
        """THE unified method for processing any interaction.

        Handles initial input, resumes, and interrupts all in one place.
        """
        # Validate exactly one input type is provided
        if (user_input is None) == (resume_data is None):
            raise ValueError("Exactly one of user_input or resume_data must be provided")

        if not self.agent_graph:
            self.console.print("[red]Agent not available.[/red]")
            return

        try:
            # Show appropriate status
            status_msg = "[dim]Resuming...[/dim]" if resume_data else "[dim]Processing...[/dim]"

            with self.console.status(status_msg, spinner="dots"):
                # Call the unified graph method
                result = await self.agent_graph.process_turn(
                    session_id=self.session_id,
                    workspace=str(self.workspace),
                    user_input=user_input,
                    resume_data=resume_data
                )

            # Check for interrupt and delegate to handler
            if result.get("__interrupt__"):
                interrupt_payload = self._extract_interrupt_payload(result["__interrupt__"])
                if interrupt_payload:
                    await self._handle_interrupt_inline(interrupt_payload)
                    return

            # No interrupt - display normal result
            self._display_result(result)

        except Exception as e:
            self.console.print(f"[red]Error: {e}[/red]")

    def _extract_interrupt_payload(self, interrupt_data) -> Optional[dict]:
        """Extract interrupt payload from various formats."""
        if isinstance(interrupt_data, list) and len(interrupt_data) > 0:
            # Check if it's an interrupt object with .value or direct dict
            first_item = interrupt_data[0]
            return first_item.value if hasattr(first_item, 'value') else first_item
        elif isinstance(interrupt_data, dict):
            # Direct dict payload
            return interrupt_data
        return None

    def _display_result(self, result: dict) -> None:
        """Pure display function - just renders the result."""
        # Display response
        if result.get("response"):
            response_md = Markdown(result["response"])
            self.console.print(Panel(response_md,
                                    title=f"Agent ({result.get('phase', 'Unknown')})",
                                    border_style="green"))

        # Show errors
        if result.get("errors"):
            for error in result["errors"]:
                self.console.print(f"[red]Error: {error}[/red]")

        # Show artifacts
        if result.get("artifacts"):
            self.console.print("[bold]Generated files:[/bold]")
            for artifact in result["artifacts"]:
                type_, path = decode_artifact(artifact)
                self.console.print(f"  • {path}", style="dim")

        self.console.print()

    def _display_interrupt_ui(self, payload: dict) -> None:
        """Pure display function - renders interrupt UI."""
        interrupt_type = payload.get("type")

        if interrupt_type == "tool_approval":
            # Tool approval display
            ui_response = payload.get("ui_response", "")
            title = "🔧 Tool Execution Approval"
            self.console.print(Panel(ui_response, title=title, border_style="yellow"))
            self.console.print("\n[green]Enter[/green] - Approve and execute")
            self.console.print("[yellow]Text[/yellow] - Provide feedback to refine")
            self.console.print("[cyan]q[/cyan] - More options\n")
        elif interrupt_type == "finalize":
            # Phase transition display
            current_phase = payload.get("current_phase", "")
            next_phase = payload.get("next_phase", "")
            ui_response = payload.get("ui_response", "")

            # Display the full plan/output first if available
            if ui_response:
                response_md = Markdown(ui_response)
                self.console.print(Panel(response_md, title=f"Agent ({current_phase})", border_style="green"))
                self.console.print()

            # Display options (no summary line)
            options_text = (
                f"[bold]Phase: {current_phase}[/bold]\n\n"
                f"[bold]Options:[/bold]\n"
                f"• Press [green]Enter[/green] to proceed to {next_phase}\n"
                f"• Enter text to provide feedback and stay in {current_phase}\n"
                f"• Type [yellow]'q'[/yellow] for more options"
            )
            self.console.print(Panel(options_text, title=f"Phase Complete: {current_phase}", border_style="cyan"))
        else:
            # Fail-fast: Raise error for unexpected interrupt types
            raise ValueError(
                f"Invalid interrupt type: {interrupt_type!r}. "
                f"Expected one of: 'tool_approval', 'finalize'"
            )

    async def _handle_interrupt_inline(self, interrupt_payload: dict) -> None:
        """Handle interrupt display and user input - minimal version for recursion."""
        # Display UI
        self._display_interrupt_ui(interrupt_payload)

        # Get prompt label
        interrupt_type = interrupt_payload.get("type")
        if interrupt_type == "tool_approval":
            prompt_label = "Your choice"
        elif interrupt_type == "finalize":
            current_phase = interrupt_payload.get("current_phase", "")
            prompt_label = f"[bold blue]{current_phase}[/bold blue]"
        else:
            # Fail-fast: Raise error for unexpected interrupt types
            raise ValueError(
                f"Invalid interrupt type: {interrupt_type!r}. "
                f"Expected one of: 'tool_approval', 'finalize'"
            )

        try:
            user_choice = Prompt.ask(prompt_label)
        except (EOFError, KeyboardInterrupt):
            self.console.print("\n[dim]Exiting... (session preserved)[/dim]")
            return  # Just exit CLI, preserve graph state

        # Process choice
        if user_choice == "":
            await self.process_turn(resume_data={"action": "proceed"})
        elif user_choice.lower() == "q":
            self.console.print("\n[bold]More Options:[/bold]")
            self.console.print("• Type [red]'q'[/red] to quit the application")
            self.console.print("• Type [cyan]'b'[/cyan] to go back to previous phase")
            self.console.print("• Press [green]Enter[/green] to cancel")

            try:
                option = Prompt.ask("[bold]Choose option[/bold]")
            except (EOFError, KeyboardInterrupt):
                self.console.print("\n[dim]Returning to menu...[/dim]")
                await self._handle_interrupt_inline(interrupt_payload)
                return

            if option.lower() == "q":
                self.console.print("[dim]Goodbye! (session preserved)[/dim]")
                return  # Just exit CLI, preserve graph state
            elif option.lower() == "b":
                await self.process_turn(resume_data={"action": "back"})
            else:
                # Cancel - recursively show the same interrupt
                await self._handle_interrupt_inline(interrupt_payload)
        else:
            await self.process_turn(resume_data={
                "action": "refine",
                "feedback": user_choice
            })

    
    
    async def run(self) -> None:
        """Run interactive CLI loop."""
        try:
            while True:
                try:
                    user_input = Prompt.ask("[bold blue]cz_agent[/bold blue]")

                    # Unified 'q' behavior - show options like in interrupts
                    if user_input.strip().lower() == 'q':
                        self.console.print("\n[bold]Options:[/bold]")
                        self.console.print("• Type [red]'q'[/red] to quit the application")
                        self.console.print("• Press [green]Enter[/green] to continue")

                        option = Prompt.ask("[bold]Choose option[/bold]")
                        if option.lower() == 'q':
                            self.console.print("[dim]Goodbye![/dim]")
                            break
                        else:
                            continue  # Back to main prompt

                    # Process normal input
                    await self.process_turn(user_input=user_input)

                except KeyboardInterrupt:
                    self.console.print("\n[dim]Use 'q' for options or Ctrl+C again.[/dim]")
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
@click.option("--config-dir", "-c", default=None, help="Configuration directory")
def main(
    workspace: str = "./workspace",
    session_id: Optional[str] = None,
    db_path: str = "./agent_state.db",
    config_dir: Optional[str] = None
) -> None:
    """cz_agent: Single-agent CLI for Quantum ESPRESSO calculations."""

    # Set config directory environment variable if provided
    if config_dir:
        import os
        os.environ['CZ_AGENT_CONFIG_DIR'] = config_dir

    # Direct instantiation - no context
    app = CLIApp(workspace, session_id, db_path)
    
    try:
        asyncio.run(app.run())
    except KeyboardInterrupt:
        pass  # Clean exit on Ctrl+C


if __name__ == "__main__":
    main()