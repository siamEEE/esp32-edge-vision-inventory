# ESP32-S3 inspection-controller OLED simulation
Open https://wokwi.com/projects/new/esp32-s3. Replace the sketch.ino and diagram.json tabs with these files.
Add Adafruit SSD1306, Adafruit GFX Library and Adafruit BusIO from Wokwi's Library Manager (or use the supplied libraries.txt).
Start simulation. The five stored test cases run automatically, then the first scene remains on the OLED. NEXT advances; INSPECT repeats the selected scene. Serial commands n/i/a also work.
OLED displays the candidate/detected name, recorded top-1 confidence and recorded CNN-only inference latency. The green LED indicates the acceptance gate; yellow indicates uncertainty. The header explicitly says REPLAY.
The model outputs and latencies are taken from five selected live six-class prototype screenshots. They are not fresh measurements or predictions from Wokwi. This verifies display integration, I2C, confidence decision handling and UI behavior in a functional simulation. Do not present it as live camera/CNN simulation, or as an accuracy test.
The simulation-only OLED and indicators are not connected to the deployed hardware. No firmware flashing is required.
Wiring: I2C SDA GPIO8, SCL GPIO9, address 0x3C; VCC simulated 3.3 V, GND.
Host-checked decision and rendering calls; live Wokwi execution not verified.
