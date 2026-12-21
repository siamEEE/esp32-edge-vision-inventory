# One launcher: run Flash/Switch from ESP-IDF terminal, CNN/YOLO from ordinary PowerShell.
param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('Flash','CNN','Switch','YOLO','List')]
    [string]$Action,
    [ValidateSet('pilot6','morning10','morning10small','gray10','color10')]
    [string]$Mode,
    [string]$Port = 'COM3',
    [string]$TinyRoot = 'D:\Dev\electronics_tinyml',
    [string]$Project = 'D:\Dev\esp32_idf_tests\electronics_inventory',
    [string]$YoloRoot = 'D:\Dev\electronics_yolo'
)
$ErrorActionPreference = 'Stop'
$py = Join-Path $YoloRoot '.venv\Scripts\python.exe'
$profiles = @{
    pilot6 = 'EdgeInventory_V3\artifacts_v3_pilot_v2'
    morning10 = 'EdgeInventory_14\artifacts_10_pool2'
    morning10small = 'EdgeInventory_14\artifacts_10_morning'
    gray10 = 'EdgeInventory_14\artifacts_final10'
    color10 = 'EdgeInventory_14\artifacts_color10'
}
$active = Join-Path $PSScriptRoot 'active_cnn.txt'
if ($Action -eq 'List') {
    foreach ($name in @('pilot6','morning10','morning10small','gray10','color10')) {
        $path = Join-Path $TinyRoot $profiles[$name]
        $present = Test-Path "$path\model_info.json"
        Write-Host "$name : present=$present : $path"
    }
    return
}
if (!(Test-Path $py)) {throw "Missing Python executable: $py"}
if ($Action -eq 'YOLO') {
    $weights = Join-Path $YoloRoot 'runs\detect\runs\electrocom61_extended\weights\best.pt'
    if (!(Test-Path $weights)) {throw "Missing trained YOLO weights: $weights"}
    & $py "$PSScriptRoot\esp32_usb_yolo_final.py" --port $Port --model $weights --out (Join-Path $YoloRoot 'demo_results\usb_yolo') --device 0 --conf 0.25 --http-port 8767
    if ($LASTEXITCODE -ne 0) {throw "YOLO viewer exited with code $LASTEXITCODE"}
    return
}
if (!$Mode) {
    if ($Action -ne 'CNN') {throw 'Specify -Mode pilot6, morning10 or color10 when flashing.'}
    if (!(Test-Path $active)) {throw 'No recorded successful flash. Specify -Mode for the model already flashed.'}
    $Mode = (Get-Content $active -Raw).Trim()
}
if (!$profiles.ContainsKey($Mode)) {throw "Unknown profile $Mode"}
$artifact = Join-Path $TinyRoot $profiles[$Mode]
foreach ($file in @('component_model.h','component_labels.h','golden_test.h','model_info.json','components_int8.tflite')) {
    if (!(Test-Path "$artifact\$file")) {throw "Missing $artifact\$file. No training or flashing performed."}
}
& $py "$PSScriptRoot\verify_artifact.py" $artifact $Mode
if ($LASTEXITCODE -ne 0) {throw 'Artifact verification failed. No flashing performed.'}
if ($Action -in @('Flash','Switch')) {
    Get-Command ninja,idf.py -ErrorAction Stop | Out-Null
    $main = Join-Path $Project 'main'
    $source = Get-Content "$main\main.c" -Raw
    if (!($source.Contains('LOCAL_BEGIN') -and $source.Contains('LOCAL_JPEG') -and $source.Contains('edge_classify_jpeg'))) {throw 'Unexpected camera firmware. No changes made.'}
    # Refuse to modify firmware if a dashboard/monitor still owns COM3.
    & $py -c "import serial,sys; s=serial.Serial(port=None,baudrate=115200,timeout=0.2); s.dtr=False; s.rts=False; s.port=sys.argv[1]; s.open(); s.close()" $Port
    if ($LASTEXITCODE -ne 0) {throw "Close all USB viewers and IDF monitor using $Port, then retry."}
    $backup = Join-Path $Project ('demo_backup_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
    New-Item -ItemType Directory -Path $backup | Out-Null
    $files = @('edge_classifier.cc','component_model.h','component_labels.h','golden_test.h')
    foreach ($file in $files) {Copy-Item "$main\$file" "$backup\$file"}
    Write-Host "Firmware source backup: $backup"
    $firmware = if ($Mode -eq 'color10') {'firmware_color'} else {'firmware_gray'}
    try {
        Copy-Item "$PSScriptRoot\$firmware\edge_classifier.cc" "$main\edge_classifier.cc" -Force
        foreach ($file in $files[1..3]) {Copy-Item "$artifact\$file" "$main\$file" -Force}
        Push-Location $Project
        try {
            & ninja -C build -j 1
            if ($LASTEXITCODE -ne 0) {throw 'Build failed. Flash not attempted.'}
            # After this point an unsuccessful flash could change the physical device.
            if (Test-Path $active) {Remove-Item $active}
            & idf.py -p $Port flash
            if ($LASTEXITCODE -ne 0) {throw 'Flashing failed. Device state unknown; flash a known model again.'}
        } finally {Pop-Location}
    } catch {
        foreach ($file in $files) {Copy-Item "$backup\$file" "$main\$file" -Force}
        throw
    }
    Set-Content -LiteralPath $active -Value $Mode -Encoding ascii
    Write-Host "Flashed: $Mode"
    if ($Action -eq 'Flash') {return}
    Start-Sleep -Seconds 1
}
Write-Host "Starting CNN dashboard for $Mode. Actual predictions come from device USB."
& $py "$PSScriptRoot\esp32_cnn_unified.py" --port $Port --artifacts $artifact --http-port 8768
if ($LASTEXITCODE -ne 0) {throw "CNN viewer exited with code $LASTEXITCODE"}
