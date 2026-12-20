from collections.abc import Iterator

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.live import Live

from proteovox.config import GenerationConfig
from proteovox.providers.gemini import GeminiProvider


class ProteovoxCLI:
    def __init__(self):
        self.console = Console()
        self.config = GenerationConfig()
        self.provider = GeminiProvider(
            model="gemini-3.5-flash-lite"
        )
        self.running = True

        self.commands = {
            "/help": self.show_help,
            "/model": self.change_model,
            "/config": self.show_config,
            "/temperature": self.set_temperature,
            "/top_p": self.set_top_p,
            "/max_tokens": self.set_max_tokens,
            "/stream": self.toggle_stream,
            "/stats": self.show_stats,
            "/reset": self.reset_session,
            "/exit": self.exit
        }

    # ==============================
    # UI
    # ==============================

    def show_banner(self):
        logo = r"""
          /\  /\  /\      ____            _
          ||  ||  ||     |  _ \ _ __ ___ | |_ ___  _____   _____  __
          ||  ||  ||     | |_) | '__/ _ \| __/ _ \/ _ \ \ / / _ \ \/ /
          \___||___/     |  __/| | | (_) | ||  __/ (_) \ V / (_) >  <
              ||         |_|   |_|  \___/ \__\___|\___/ \_/ \___/_/\_\
              ||
              ||     
              \/
        """
        self.console.print(
            Panel(
                f"[bold bright_white]{logo}[/]\n"
                "[italic]Many minds. One voice.[/]\n\n"
                f"[dim]Provider:[/] {self.provider.name}\n"
                f"[dim]Model:[/] {self.provider.model}\n"
                "[dim]Version:[/] 0.1.0",
                border_style="bright_white",
                padding=(1, 2)
            )
        )

        self.console.print(
            "[dim]Type /help for available commands.[/]\n"
        )

    def render_response(self, response: str):
        self.console.print("\n[bold bright_white]Gemini[/]")
        self.console.print(Markdown(response))
        self.console.print()

    def render_stream(self, chunks: Iterator[str]):
        self.console.print("\n[bold bright_white]Gemini[/]")

        response = ""

        with Live(
            Markdown(""),
            console=self.console,
            refresh_per_second=10
        ) as live:
            for chunk in chunks:
                response += chunk
                live.update(Markdown(response))

        self.console.print()

        return response

    def show_error(self, message: str):
        self.console.print(
            Panel(
                message,
                title="Error",
                border_style="red"
            ),
            markup=False
        )

    # ==============================
    # COMMAND HANDLERS
    # ==============================

    def show_help(self, args: str = ""):
        table = Table(
            title="Available commands",
            border_style="bright_white"
        )

        table.add_column("Command", style="white")
        table.add_column("Description")

        descriptions = {
            "/help": "Show available commands",
            "/model": "Change model",
            "/config": "Show generation configuration",
            "/temperature": "Set temperature",
            "/top_p": "Set top_p",
            "/max_tokens": "Set maximum output tokens",
            "/stream": "Toggle streaming",
            "/stats": "Show session statistics",
            "/reset": "Reset conversation",
            "/exit": "Exit Proteovox"
        }

        for command, description in descriptions.items():
            table.add_row(command, description)

        self.console.print(table)

    def change_model(self, args: str):
        try:
            models = self.provider.list_models()

            if not args:
                for model in models:
                    self.console.print(f"  {model}", markup=False)
                return

            if args not in models:
                self.show_error(
                    f"Model '{args}' not found.\n"
                    "Use /model to view available models."
                )
                return

            if args == self.provider.model:
                self.console.print("[dim]Model is already active.[/]")
                return

            self.provider.model = args
            self.provider.reset()

            self.console.print(
                f"[green]Active model:[/] {self.provider.model}"
            )

        except Exception as error:
            self.show_error(str(error))


    def show_config(self, args: str):
        table = Table(
            title="Generation Configuration",
            border_style="white"
        )

        table.add_column("Parameter", style="dim")
        table.add_column("Value", style="bold white")

        for key, value in self.config.model_dump().items():
            table.add_row(key, str(value))

        self.console.print(table)

    def set_temperature(self, args: str):
        try:
            self.config.temperature = float(args)

            self.console.print(
                f"[green]Temperature:[/] {self.config.temperature}"
            )

        except ValueError as error:
            self.show_error(str(error))

    def set_top_p(self, args: str):
        try:
            self.config.top_p = float(args)

            self.console.print(
                f"[green]top_p:[/] {self.config.top_p}"
            )

        except ValueError as error:
            self.show_error(str(error))

    def set_max_tokens(self, args: str):
        try:
            self.config.max_output_tokens = int(args)

            self.console.print(
                f"[green]Maximum output tokens:[/] {self.config.max_output_tokens}"
            )
        
        except ValueError as error:
            self.show_error(str(error))

    def toggle_stream(self, args: str):
        self.config.stream = not self.config.stream

        self.console.print(
            f"[green]Streaming:[/] {self.config.stream}"
        )


    def show_stats(self, args: str):
        stats = self.provider.get_session_stats()

        table = Table(
            title="Session Statistics",
            border_style="white"
        )

        table.add_column("Metric", style="dim")
        table.add_column("Value", style="bold white")

        for key, value in stats.items():
            table.add_row(
                key.replace("_", " ").title(),
                str(value)
            )

        self.console.print(table)

    def reset_session(self, args: str):
        self.provider.reset()
        self.console.print("[green]Session reset successfully.[/]")

    def exit(self, args: str = ""):
        self.running = False

    # ==============================
    # COMMAND ROUTING
    # ==============================

    def handle_command(self, user_input: str):
        parts = user_input.split(maxsplit=1)

        command = parts[0].lower()
        args = parts[1] if len(parts) > 1 else ""

        handler = self.commands.get(command)

        if handler is None:
            self.show_error(f"Unknown command: {command}")
            return

        handler(args)

    # ==============================
    # GENERATION
    # ==============================

    def handle_prompt(self, prompt: str):
        try:
            if self.config.stream == False:
                response = self.provider.generate(prompt=prompt, config=self.config)
                self.render_response(response=response)

            elif self.config.stream == True:
                response = self.provider.stream(prompt=prompt, config=self.config)
                self.render_stream(chunks=response)
        except Exception as error:
            return self.show_error(str(error))

        

    # ==============================
    # APPLICATION LOOP
    # ==============================

    def run(self):
        self.show_banner()

        try:
            while self.running:
                user_input = self.console.input(
                    "[bold white]❯ You:[/] "
                ).strip()

                if not user_input:
                    continue

                if user_input.startswith("/"):
                    self.handle_command(user_input)
                else:
                    self.handle_prompt(user_input)

        except (KeyboardInterrupt, EOFError):
            self.running = False

        self.console.print(
            "\n[dim]Session closed. Goodbye![/]"
        )


if __name__ == "__main__":
    try:
        cli = ProteovoxCLI()
    except Exception as error:
        Console().print(
            f"Initialization error: {error}",
            style="red",
            markup=False
        )
        raise SystemExit(1)

    cli.run()