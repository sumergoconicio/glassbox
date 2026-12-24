// Module: glassbox-cli compatibility executable.
// File: litx.rs.
// Responsibility: Keep the legacy `litx` command on the same compiled implementation as `glassbox`.

fn main() -> std::process::ExitCode {
    glassbox_cli::cli_main()
}
