@echo off
rem Keyhole without its window, from a terminal (app/cli.mjs, docs/other-tools.md): keyhole-cli --help lists its commands.
setlocal
set "here=%~dp0"
rem To a file that it found on the PATH by a name in quotes cmd gives the current folder for its own: the PATH says which it is.
if not exist "%here%app\cli.mjs" for %%i in (keyhole-cli.cmd) do set "here=%%~dp$PATH:i"
set "node=node"
if exist "%here%runtime\node.exe" set "node=%here%runtime\node.exe"
rem A goto to no label ends this file before the command runs: else a Ctrl+C there would end in cmd's question whether to terminate the batch job.
endlocal & goto #_undefined_# 2>nul || "%node%" "%here%app\cli.mjs" %*
