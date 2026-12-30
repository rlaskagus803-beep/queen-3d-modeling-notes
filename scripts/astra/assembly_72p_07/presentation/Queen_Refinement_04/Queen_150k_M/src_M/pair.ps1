Add-Type -AssemblyName System.Drawing
$k=Split-Path $PSScriptRoot; $j=Join-Path (Split-Path $k) Queen_150k_L
function Write-QueenPair($name,$files,$side){
 $dest=Join-Path $k ($name+'.png')
 if(Test-Path $dest){throw $dest}
 $bmp=[Drawing.Bitmap]::new(2*$side,42+$side*$files.Count)
 $g=[Drawing.Graphics]::FromImage($bmp);$g.Clear([Drawing.Color]::FromArgb(48,51,62))
 $font=[Drawing.Font]::new('Arial',17)
 for($a=0;$a -lt 2;$a++){
 $g.DrawString(@('L','M')[$a],$font,[Drawing.Brushes]::White,($a*$side+15),6)
 $r=0
 foreach($file in $files){
 $im=[Drawing.Image]::FromFile((Join-Path @($j,$k)[$a] $file))
 $rect=[Drawing.Rectangle]::new(($side*$a),(42+$r*$side),$side,$side)
 $src=[Drawing.Rectangle]::new(0,0,$im.Width,$im.Height)
 if($name.StartsWith('05')){$src=[Drawing.Rectangle]::new(370,32,610,610)}
 if($name.StartsWith('06')){$src=[Drawing.Rectangle]::new(0,104,1350,1350)}
 $g.DrawImage($im,$rect,$src,[Drawing.GraphicsUnit]::Pixel);$im.Dispose();$r++
 }}
 $bmp.Save($dest,[Drawing.Imaging.ImageFormat]::Png);$g.Dispose();$bmp.Dispose()
}
Write-QueenPair '01_목과옷깃' @('GLB_QA\neck_0_lit.png','GLB_QA\neck_35_lit.png','GLB_QA\neck_90_lit.png','GLB_QA\neck_0_flat.png') 580
Write-QueenPair '02_허리' @('GLB_QA\waist_0_lit.png','GLB_QA\waist_25_lit.png','GLB_QA\waist_0_flat.png') 640
Write-QueenPair '03_의상하부' @('GLB_QA\under_lit.png','GLB_QA\bottom_lit.png','GLB_QA\bottom_flat.png') 600
Write-QueenPair '04_후하방' @('GLB_QA\back_below_lit.png','GLB_QA\below_flat.png','GLB_QA\back_below_clay.png') 600
Write-QueenPair '05_얼굴과컬' @('lit_000.png','lit_035.png','lit_090.png') 610
Write-QueenPair '06_뒷면' @('lit_180.png') 1120


