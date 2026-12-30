$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot
$info=Get-Content "$root\verification.json" -Raw | ConvertFrom-Json
foreach($ext in 'glb','blend'){
 if((Get-FileHash "$root\Queen_NoRose_150k.$ext").Hash -ne $info.$ext.sha256){throw $ext}
}
if($info.constant_white.Count -or $info.emission_postpatch_used){throw 'emission'}
foreach($key in 'meshes','triangles','materials','images'){
 if($info.glb.$key -ne $info.blend.$key){throw $key}
}
Add-Type -AssemblyName System.Drawing
function Test-QueenImage($file,$w,$h){
 $img=[Drawing.Image]::FromFile($file)
 try{if($img.Width -ne $w -or $img.Height -ne $h){throw $file}}finally{$img.Dispose()}
}
foreach($a in '000','035','090','180'){Test-QueenImage "$root\lit_$a.png" 1350 1890}
foreach($v in 'neck_0','neck_35','neck_90','waist_0','waist_25','back_below','below','bottom','under'){
 foreach($mode in 'lit','flat','clay'){Test-QueenImage "$root\GLB_QA\${v}_$mode.png" 758 758}
}
$tables=Get-ChildItem $root -Filter '0?_*.png'
if($tables.Count -ne 6){throw 'comparison'}
foreach($f in $tables){$img=[Drawing.Image]::FromFile($f.FullName);$f.Name;$img.Dispose()}
'Hashes, counts, emission, 31 renders and 6 tables OK'
