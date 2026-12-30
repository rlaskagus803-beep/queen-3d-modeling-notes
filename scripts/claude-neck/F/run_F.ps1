$env:PYTHONDONTWRITEBYTECODE = 1
$root = Split-Path $PSScriptRoot
$b = 'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
& $b -b -P "$PSScriptRoot\build_F.py" -- "$root\surface_F" "$root\trial_F" 2>&1 | Select-String 'BUILT|Error|Traceback|File '
& $b -b -P "$PSScriptRoot\render_F.py" -- "$root\trial_F\Queen_NoRose_150k.glb" "$root\trial_F\qa" 2>&1 | Select-String 'DONE|Error|Traceback|File '
& $b -b -P "$PSScriptRoot\render_F.py" -- "$root\trial_E\Queen_NoRose_150k.glb" "$root\diag\qa_E_same_views" 2>&1 | Select-String 'DONE|Error|Traceback|File '
