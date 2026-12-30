param([string]$name)
$env:PYTHONDONTWRITEBYTECODE = 1
$root = Split-Path $PSScriptRoot
$b = 'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
& $b -b -P "$PSScriptRoot\build.py" -- "$root\surface_$name" "$root\trial_$name" 2>&1 | Select-String 'BUILT|Error|Traceback|File '
& $b -b -P "$PSScriptRoot\render.py" -- "$root\trial_$name\Queen_NoRose_150k.glb" "$root\trial_$name\qa" 2>&1 | Select-String 'DONE|Error|Traceback|File '
