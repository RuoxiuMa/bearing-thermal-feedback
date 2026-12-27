param([string]$Job)
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
Add-Type -Path (Join-Path $PSScriptRoot 'Dynamics.cs') -CompilerOptions '/optimize+'
[Console]::WriteLine('ready')
while ([Console]::ReadLine() -eq 'run') {
    [ForsterDynamics.Solver]::Simulate("$Job.json","$Job.bin")
    [Console]::WriteLine('ok')
}
