# Run in ESP-IDF PowerShell. Never flashes or overwrites physical camera firmware.
param(
    [string]$ReferenceProject = 'D:\Dev\esp32_idf_tests\component_inference',
    [string]$Artifacts = 'D:\Dev\esp32_idf_tests\electronics_inventory\main',
    [string]$Destination = 'D:\Dev\esp32_idf_tests\inventory_wokwi'
)
$ErrorActionPreference = 'Stop'
if (Test-Path $Destination) {
    $Destination = "$Destination-" + (Get-Date -Format 'yyyyMMdd_HHmmss')
}
$manifest = Join-Path $ReferenceProject 'main\idf_component.yml'
$config = Join-Path $ReferenceProject 'sdkconfig'
if (!(Test-Path $manifest) -or !(Test-Path $config)) {throw "Could not locate the verified component_inference project's manifest and sdkconfig."}
$names = @('component_model.h','component_labels.h','golden_test.h')
foreach ($name in $names) {
    if (!(Test-Path (Join-Path $Artifacts $name))) {throw "Missing $name in $Artifacts. Use the directory containing all three headers from the same model."}
}
$modelText = Get-Content (Join-Path $Artifacts 'component_model.h') -Raw
$goldText = Get-Content (Join-Path $Artifacts 'golden_test.h') -Raw
if ($modelText -notmatch 'g_component_model_len' -or $goldText -notmatch 'kGoldenExpectedClass') {throw 'Unexpected model header format.'}
New-Item -ItemType Directory -Path $Destination | Out-Null
Copy-Item -Path "$PSScriptRoot\native\*" -Destination $Destination -Recurse
Copy-Item $manifest "$Destination\main\idf_component.yml"
foreach ($name in $names) {Copy-Item (Join-Path $Artifacts $name) "$Destination\main\$name"}
# Preserve working dependency selections where possible. Do not copy stale build output.
foreach ($name in @('dependencies.lock','sdkconfig.defaults','sdkconfig.defaults.esp32s3','partitions.csv')) {
    $src = Join-Path $ReferenceProject $name
    if (Test-Path $src) {Copy-Item $src $Destination}
}
if (Test-Path "$ReferenceProject\components") {Copy-Item "$ReferenceProject\components" $Destination -Recurse}
# Simulation-only configuration: use portable kernels if supported by installed components.
# Disable task watchdog because emulated CPU execution can be slow.
$sdk = Get-Content $config -Raw
foreach ($opt in @('CONFIG_NN_ANSI_C','CONFIG_NN_OPTIMIZED','CONFIG_NN_OPTIMIZATIONS','CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN','CONFIG_ESP_TASK_WDT_EN','CONFIG_ESP_TASK_WDT_INIT','CONFIG_ESP_MAIN_TASK_STACK_SIZE')) {
    $sdk = [regex]::Replace($sdk, "(?m)^(?:# )?" + $opt + "(?:=.*| is not set)\r?\n?", '')
}
$sdk += @"

CONFIG_NN_ANSI_C=y
# CONFIG_NN_OPTIMIZED is not set
CONFIG_NN_OPTIMIZATIONS=0
# CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN is not set
# CONFIG_ESP_TASK_WDT_EN is not set
# CONFIG_ESP_TASK_WDT_INIT is not set
CONFIG_ESP_MAIN_TASK_STACK_SIZE=8192
"@
Set-Content -LiteralPath "$Destination\sdkconfig" -Value $sdk -Encoding ascii
Write-Host "Created independent Wokwi project: $Destination"
Write-Host "Model headers copied from: $Artifacts"
Set-Location $Destination
idf.py build
if ($LASTEXITCODE -ne 0) {throw "Build failed. Keep the original working firmware; send the first error."}
Write-Host 'Build PASS. Next: code . ; Ctrl+Shift+P > Wokwi: Start Simulator'
Write-Host 'No physical device was programmed.'
