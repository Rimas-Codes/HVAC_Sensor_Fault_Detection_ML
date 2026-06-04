## 📋 Overview

Building HVAC systems depend on hundreds of sensors to make control decisions. When a sensor fails silently, the Building Management System (BMS) keeps making decisions based on wrong data — wasting energy and causing discomfort without triggering any alarm.

This project implements an **LSTM Autoencoder** for semi-supervised detection of five common HVAC sensor faults:

| Fault Type | What Happens | Energy Impact |
|------------|--------------|----------------|
| **Stuck sensor** | Temperature reading frozen at one value | HVAC overcools/overheats continuously |
| **Drifting sensor** | Reading slowly deviates from true value | Setpoints are chased based on wrong data |
| **Clogged filter** | Differential pressure rises gradually | Fan works harder, airflow drops |
| **Stuck damper** | Damper position fixed regardless of command | Zones under/over-ventilated |
| **Sensor bias** | Constant offset from true value | Systematic over/under conditioning |

Traditional BMS alarms only catch binary threshold crossings — they completely miss slow, silent faults like drift and filter clogging.

## 🎯 Key Features

- **Semi-supervised learning** - Trained only on normal sensor data, no labelled fault examples needed
- **Cross-sensor relationship detection** - Identifies faults through physical constraint violations between sensors
- **Per-sensor error analysis** - Pinpoints which specific sensor is behaving abnormally
- **Multi-class fault diagnosis** - Distinguishes between 5 different fault types
- **Realistic simulation** - 1 year of HVAC sensor data with injected faults

## 🏗️ Architecture
Input (24 timesteps × N features)
→ LSTM Encoder (128 units)
→ Dropout (0.2)
→ LSTM Encoder (64 units) — compressed latent representation
→ RepeatVector
→ LSTM Decoder (64 units)
→ LSTM Decoder (128 units)
→ TimeDistributed Dense — output layer
