# Run from ESP-IDF PowerShell. Only replace edge classifier + generated headers.
param(
  [string]$Project = 'D:\Dev\esp32_idf_tests\electronics_inventory',
  [string]$Artifacts = "$PSScriptRoot\artifacts_color10"
)
$ErrorActionPreference = 'Stop'
$Main = Join-Path $Project 'main'
if (!(Test-Path "$Main\main.c") -or !(Test-Path "$Main\edge_classifier.cc")) {throw 'Wrong ESP-IDF project path'}
$source = Get-Content "$Main\main.c" -Raw
if (!($source.Contains('LOCAL_BEGIN') -and $source.Contains('LOCAL_JPEG') -and $source.Contains('edge_classify_jpeg'))) {throw 'Current main.c is not the working USB firmware. STOP; do not overwrite it.'}
$names = @('component_model.h','component_labels.h','golden_test.h','model_info.json')
foreach ($n in $names) {if (!(Test-Path "$Artifacts\$n")) {throw "Missing $n; finish training first."}}
$info = Get-Content "$Artifacts\model_info.json" -Raw | ConvertFrom-Json
if ($info.input_shape.Count -ne 4 -or ($info.input_shape -join ',') -ne '1,96,96,3') {throw 'Model input contract mismatch'}
if ($info.labels.Count -lt 2) {throw 'Model label count invalid'}
$backup = Join-Path $Project ("color_backup_" + (Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory -Path $backup | Out-Null
Copy-Item "$Main\*" $backup -Recurse
Copy-Item "$PSScriptRoot\firmware_color\edge_classifier.cc" "$Main\edge_classifier.cc" -Force
foreach ($n in @('component_model.h','component_labels.h','golden_test.h')) {Copy-Item "$Artifacts\$n" "$Main\$n" -Force}
Write-Host "Color-aware source installed. Backup: $backup"
Write-Host "Only changed edge_classifier.cc and 3 generated headers. main.c and sdkconfig untouched."
Write-Host "NEXT: cd $Project ; ninja -C build -j 1 ; idf.py -p COM3 flash"
