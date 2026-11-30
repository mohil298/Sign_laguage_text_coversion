# Sign to Text

A Streamlit application that predicts ASL alphabet or word signs from a live webcam stream or an uploaded image, then helps assemble predictions into a message.

## Table of Contents

- [Aim](#aim)
- [Project Overview](#project-overview)
- [Demo](#demo)
- [Features](#features)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
- [Usage](#usage)
- [Project Report](#project-report)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)

## Aim

This project aims to create a sign language translator using machine learning techniques and Python programming. The application utilizes various modules, primarily Mediapipe, Landmark, and Random Forest algorithms to interpret and translate sign language gestures into text or spoken language.

## Project Overview

Sign language is a crucial form of communication for individuals with hearing impairments. This project focuses on bridging the communication gap by creating a tool that can interpret sign language gestures in real-time and convert them into understandable text or speech.

The project uses MediaPipe to find hand landmarks and the trained scikit-learn model in `model.p` to classify signs in a live webcam stream. Webcam capture targets the reference clip's 822×648 resolution at 30 fps; prediction runs separately from video rendering and stabilizes labels over recent frames. A word sign held steadily for 4.5 seconds is added to the message automatically. The model predicts individual letters and a small set of word signs; it does not predict full sentences. The interface suggests words from partial spelling and phrase completions from the message.

<img src="hand-signs-of-the-ASL-Language.png"  width="60%"/>

> American Sign Language Convention for Alphabets.

<img src="sign%20language%202.jpg"  width="60%"/>

> Custom Sign Language for Words / Sentences.

## Demo

Showcasing a demonstration of the Realtime Sign Language Detection 



https://github.com/user-attachments/assets/36d57256-4a54-4977-b54c-4cf615ab5204



## Features
* **Real-time sign language recognition**: Captures hand gestures using the Mediapipe library to track landmarks and movements.
* **Landmark analysis**: Utilizes Landmark module to extract key points and gestures from hand movements.
* **Machine learning translation**: Employs Random Forest algorithm to classify and interpret gestures into corresponding text.
* **Text-to-speech**: For better communication the text can be converted to spoken language using the speech synthesis.

## Getting Started
To get started with the Sign Language Translator, follow these steps:

### Prerequisites

1. **Python**: Provides a vast array of libraries and frameworks for machine learning, computer vision, and data processing.
2. **Scikit-learn**: For the Random Forest sign classifier.
3. **Numpy**: For numerical computations and data manipulation.
4. **Mediapipe**: For hand tracking and landmark detection.
5. **OpenCV**: For image processing.
6. **Streamlit**: Web interface for live camera, image uploads, predictions, and message building.
7. **Streamlit-WebRTC**: Streams webcam frames to the live prediction callback.

### Installation

1. Clone the repository:

```shell
git clone https://github.com/uzibytes/sign2text.git
```
```shell
cd sign2text
```

2. Create and activate a virtual environment:

  ```shell
  python -m venv venv
  ```
  ```shell
  source venv/bin/activate  # On Windows use `venv\Scripts\activate`
  ```

3. Install required libraries:

  ```shell
  pip install -r requirements.txt
  ```

4. Ensure a webcam is connected to your system.

## Usage

1. Start the Streamlit application:
    ```bash
    streamlit run app.py
    ```

2. Open your web browser and navigate to :
   ```bash
    http://localhost:8501/
    ```

4. In **Live webcam** mode, click **START** and allow camera access. The sign label updates over the live video; hold a word sign for 4.5 seconds to add it automatically. Use **Add current prediction to text** for alphabet signs, and choose suggested words to complete partial spelling. Upload image mode remains available. Sentence suggestions are phrase completions, not model-generated sentence predictions.

## Model report

Run `python model_report.py` from the project folder to create `model_report/` with the saved model's method and parameters, dataset/class counts, a reproducible train/validation/test diagnostic, a test confusion matrix, and diagnostic charts. The existing `model.p` does not record its original split or score, so the script labels newly calculated metrics separately and does not overwrite the saved model. Run `python train_classifier.py` only when you intentionally want to train a new model; it records metrics and split metadata with that new model.

## Project Report
For detailed insights, analysis, and findings, refer to the Project Report provided in the repository or [click here](https://drive.google.com/file/d/1he-xNEdvnj6nGKRLIHwnSalA8uVaDp3C/view?usp=sharing).

## Contributing
Contributions are welcome! If you'd like to contribute to this project, feel free to open issues, create pull requests, or reach out to discuss potential improvements.

## License
This section states that the Realtime Sign Language Detection Using LSTM Model project is released under the MIT License. It briefly describes the terms and conditions of the license, such as the permission to use, modify, and distribute the project, with appropriate attribution. It provides a link to the full text of the MIT License for further reference.

## Contact
This is a Final Year B.Tech Project for the session 2020-24. This project is completed under the Guidance of **Dr. Shashi Raj** _(Assistant Professor, Dept. of CSE, Bakhtiyarpur College of Engineering, Patna)_. 
This is a group project and the members are :
1. [Ujjwal Raj](https://github.com/uzibytes) - 20105126034 <a href="https://www.linkedin.com/in/uraj/"> <img src="https://img.shields.io/badge/ujjwal-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" alt="Connect on LinkedIn"></a>
2. [Krishna Raj](https://github.com/krishna-raz) - 20105126040 <a href="https://www.linkedin.com/in/iamkrishnaraj/"> <img src="https://img.shields.io/badge/krishna-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" alt="Connect on LinkedIn"></a>
3. [Prashant Kumar](https://github.com/PkThunderBolt) - 20105126043 <a href="https://www.linkedin.com/in/pkprashant566/"> <img src="https://img.shields.io/badge/prashant-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" alt="Connect on LinkedIn"></a>
4. [Rajnish Puri](https://github.com/RajnishPuri) - 20105126031 <a href="https://www.linkedin.com/in/rajnish-puri-804b11209/"> <img src="https://img.shields.io/badge/rajnish-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" alt="Connect on LinkedIn"></a>


For any questions or inquiries, feel free to contact.







