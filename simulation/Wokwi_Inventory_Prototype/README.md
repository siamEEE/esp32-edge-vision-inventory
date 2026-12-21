# Electronics Inventory Verification — Wokwi prototype

Two independent options. Neither modifies the working camera firmware or requires the physical ESP32. Do not use simulated timing as hardware latency.

## A. Fast web prototype (about 2 minutes)

1. Extract this ZIP.
2. Open https://wokwi.com/projects/new/esp32-s3 in Chrome or Edge.
3. Copy ALL of `web/sketch.ino` into the editor's sketch.ino tab (replace the default).
4. Copy ALL of `web/diagram.json` into the diagram.json tab.
5. Click the green Start Simulation button. The serial monitor prints the five tests automatically.
6. Click NEXT to change the scene, INSPECT to repeat, or type `a` in the serial monitor to repeat every test. Green LED means the confidence/margin acceptance criteria passed; yellow means uncertain. Acceptance is NOT proof of correct electrical connections.
7. Save the project to your own Wokwi account if desired. Take a screenshot of the running board and serial monitor, labeled **Controller simulation (recorded-output replay)**.

What it actually executes: the acceptance policy (top-1 score >= 60%, top-2 margin >= 12 percentage points), serial reporting and indicator control on the simulated MCU. The inputs are the rounded scores from five real six-class ESP32 CNN examples shown in your dashboard screenshots. The neural network and camera are not simulated in option A. The five examples are selected demonstrations, not an accuracy dataset. The indicators are simulation-only UI outputs and not part of the deployed camera hardware.

Expected: 5/5 policy checks, 2 accepted / 3 uncertain, 5/5 top-1 matches for those selected examples. The included `tests/host_check_output.txt` is an actual host execution of the exact decision-policy code with an Arduino I/O stub, NOT a Wokwi run.

## B. Actual INT8 CNN on virtual ESP32-S3 (preferred for technical evidence)

Use your already verified native ESP-IDF v5.5.6 TFLite Micro environment. The script copies the model, labels and golden input/output from the current physical firmware source (or a selected training artifact folder), builds a completely separate camera-free project, and adds Wokwi configuration. No flashing.

From ESP-IDF PowerShell:

```powershell
cd "$HOME\Downloads"
Expand-Archive -LiteralPath ".\Wokwi_Inventory_Prototype.zip" -DestinationPath ".\Wokwi_Inventory_Prototype"
cd ".\Wokwi_Inventory_Prototype"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\prepare_native.ps1
```

By default, reads the existing deployed headers from:
`D:\Dev\esp32_idf_tests\electronics_inventory\main`
and the verified ESP-IDF environment configuration from:
`D:\Dev\esp32_idf_tests\component_inference`.

To use a different trained model, pass its artifact folder explicitly. Example (only if that folder exists):
```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\prepare_native.ps1 -Artifacts "D:\Dev\electronics_tinyml\EdgeInventory_14\artifacts_14_pool2"
```

It creates `D:\Dev\esp32_idf_tests\inventory_wokwi` (or a timestamped path if already present) and runs idf.py build. The three generated headers MUST come from the same model. Existing firmware, sdkconfig and data remain untouched.

If build succeeds:
1. Install the Wokwi Simulator extension in VS Code (extension ID Wokwi.wokwi-vscode). Follow its licensing/sign-in prompts if required.
2. Open the new project folder printed by the script (File > Open Folder).
3. Press Ctrl+Shift+P and select **Wokwi: Start Simulator**.
4. Wait for the actual model invocation and serial summary. Only report PASS if observed. The simulator can take longer than the real device.
5. Capture a screenshot showing the board and the real result. Do not flash this simulation project.

The firmware calls TFLite Micro AllocateTensors and Invoke, compares output to the same model's desktop TFLite golden vector and reports max INT8 difference and top-1 agreement. The reference top-1 is not necessarily the dataset ground truth. A tolerance of 2 quantized units follows the existing camera firmware's verification policy. The script requests portable kernels to avoid ESP-NN SIMD emulation issues when the installed versions support the options, and disables the task watchdog in the separate simulation project. If an older dependency does not recognize the options, its defaults may remain active. In this case or if the simulator fails, use the web prototype and existing physical golden-vector test, clearly distinguished.

## Report-ready wording

**For option A only, after running Wokwi:**
The ESP32-S3 inspection decision controller was verified in Wokwi with stored classification-score vectors obtained from physical camera experiments. The simulation exercises confidence rejection and result reporting; the camera acquisition and CNN output generation were not simulated.

**For option B only, after actual PASS:** 
The trained INT8 model was exercised in a simulated ESP32-S3 using a stored 96×96 quantized test tensor in place of camera input. The output was compared with the desktop TensorFlow Lite reference using a maximum absolute error of two integer quantization units and top-1 agreement. Imaging fidelity and execution latency were evaluated separately on physical hardware.

## Verification status

- Host: compiled and executed the web sketch's exact decision policy, five example cases and three threshold boundary cases.
- Wokwi files: JSON connection IDs and TOML syntax checked.
- Live Wokwi: NOT executed here; online editor timed out.
- Native ESP-IDF compilation and actual simulated TFLM execution: NOT tested here; this uses your local ESP-IDF dependencies and trained artifacts.
- Actual results: use the observed serial logs, not the expected text as evidence.

Official Wokwi ESP-IDF instructions: https://docs.wokwi.com/vscode/esp-idf
