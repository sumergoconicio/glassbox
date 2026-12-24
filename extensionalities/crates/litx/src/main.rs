// Module: glassbox-cli unified executable.
// File: main.rs.
// Responsibility: Thin primary `glassbox` binary entrypoint delegating to `glassbox_cli::cli_main`.

fn main() -> std::process::ExitCode {
    glassbox_cli::cli_main()
}
