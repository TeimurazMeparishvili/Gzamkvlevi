# Registers a weekly Windows scheduled task that runs the law-change monitor (feature D).
# Run once in PowerShell from the app folder:  powershell -ExecutionPolicy Bypass -File scripts\schedule_update.ps1
# Remove it later with:                       Unregister-ScheduledTask -TaskName Gzamkvlevi-UpdateLaws -Confirm:$false
$app = Split-Path -Parent $PSScriptRoot
$action = New-ScheduledTaskAction -Execute "$app\.venv\Scripts\python.exe" -Argument "-m scripts.update_docs" -WorkingDirectory $app
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday -At 9am
Register-ScheduledTask -TaskName "Gzamkvlevi-UpdateLaws" -Action $action -Trigger $trigger -Description "Re-download Georgian laws and re-index changes" -Force
