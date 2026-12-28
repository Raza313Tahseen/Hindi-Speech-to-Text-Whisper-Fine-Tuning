# Hindi Speech-to-Text Fine-Tuning Using Whisper Small

Fine-tuning OpenAI Whisper Small for Hindi Automatic Speech Recognition (ASR) using the Google FLEURS Hindi dataset. This project explores improving Hindi speech transcription through model fine-tuning and evaluates performance using Word Error Rate (WER) and Character Error Rate (CER).

## Project Overview

Automatic Speech Recognition (ASR) converts spoken language into written text. Pretrained multilingual models support Hindi, but transcription quality can vary depending on pronunciation, accents, speaking speed, and vocabulary.

In this project, I fine-tuned the pretrained Whisper Small model on the Google FLEURS Hindi dataset and compared its performance against the original model using a separate test set.

## Objectives

- Fine-tune an open-source speech recognition model for Hindi.
- Use a publicly available Hindi speech dataset.
- Train the model using a free GPU environment.
- Compare the original and fine-tuned models using WER and CER.
- Test the fine-tuned model on real-world Hindi audio.
- Analyze model improvements and limitations.

## Model and Dataset

**Base Model:** OpenAI Whisper Small

**Model Link:** [openai/whisper-small](https://huggingface.co/openai/whisper-small)

**Dataset Link:** [Google FLEURS](https://huggingface.co/datasets/google/fleurs)

The dataset contains 2,777 samples:

| Dataset Split | Samples |
|---|---:|
| Training | 2,120 |
| Validation | 239 |
| Testing | 418 |
| **Total** | **2,777** |

The test split was kept separate and was not used during training or validation.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- OpenAI Whisper Small
- Google Colab
- NVIDIA Tesla T4 GPU
- Librosa
- JiWER
- NumPy
- Pandas

## Methodology

### 1. Dataset Preparation

Loaded the Google FLEURS Hindi dataset and prepared audio recordings and corresponding text transcriptions.

### 2. Audio Preprocessing

- Resampled audio to 16 kHz.
- Extracted Whisper input features.
- Tokenized Hindi transcription labels.
- Prepared batches using a custom data collator.

### 3. Model Fine-Tuning

Fine-tuned Whisper Small using the training split on Google Colab with an NVIDIA Tesla T4 GPU.

**Training Configuration:**

- Epochs: 3
- Training batch size: 2
- Gradient accumulation steps: 4
- Learning rate: 1e-5
- Mixed precision: FP16
- Gradient checkpointing: Enabled

### 4. Model Evaluation

Evaluated the original and fine-tuned models using the same 418 held-out test samples.

Two evaluation metrics were used:

- **WER (Word Error Rate):** Measures word-level transcription errors.
- **CER (Character Error Rate):** Measures character-level transcription errors.

Both metrics were calculated using JiWER after consistent text normalization.

## Experimental Results

The fine-tuned model achieved substantially lower transcription error rates than the original Whisper Small model.

| Model | WER | CER |
|---|---:|---:|
| Original Whisper Small | 57.43% | 31.33% |
| Fine-tuned Whisper Small | 20.90% | 8.85% |

### Relative Error Reduction

- WER reduced by 63.61%.
- CER reduced by 71.75%.

These values represent relative error reductions, not accuracy scores.

Detailed evaluation results are available in `evaluation_results.csv`.

Transcription-level comparisons are available in `transcription_comparison.csv`.

## Real-World Audio Testing

After benchmark evaluation, I tested the fine-tuned model using personal Hindi voice recordings.

The audio was converted to mono and resampled to 16 kHz before inference.

The model recognized several parts of the spoken introductions, including personal information, educational background, and technical topics.

However, some errors remained, particularly in technical vocabulary, pronunciation variations, repeated phrases, and incomplete sentence generation.

These were qualitative experiments. WER and CER were not calculated because verified reference transcripts were not available.

The second recording's transcription output is available in `real_audio_demo_2.txt`.

## Repository Structure

```text
Hindi-Speech-to-Text-Whisper-Fine-Tuning/
│
├── .gitignore
├── Hindi_STT_Whisper_Fine_Tuning.ipynb.ipynb
├── README.md
├── evaluation_results.csv
├── real_audio_demo_2.txt
├── research-report.pdf.pdf
└── transcription_comparison.csv
```

## How to Run

1. Open the Google Colab notebook.
2. Select a GPU runtime if available.
3. Install the required dependencies.
4. Run the notebook cells in sequence.
5. Load the Google FLEURS Hindi dataset.
6. Fine-tune Whisper Small.
7. Evaluate the original and fine-tuned models.
8. Test the model using Hindi audio recordings.

**Google Colab Notebook:** [Open Notebook](https://colab.research.google.com/drive/165lI479_4UDvHTGITZzid7kzjtL-qtFa?usp=sharing)

## Limitations and Future Improvements

Some limitations observed during this project include:

- Limited Hindi training data.
- Variations in Hindi accents and pronunciation.
- Difficulty recognizing technical and English words in Hindi speech.
- Occasional repeated or incomplete transcriptions.

Future improvements could include:

- Training with larger and more diverse Hindi speech datasets.
- Testing on additional independent Hindi audio datasets.
- Experimenting with different training configurations.
- Improving Hindi-English code-switching recognition.
- Comparing different Whisper model sizes.

## References

1. [OpenAI Whisper Small](https://huggingface.co/openai/whisper-small)
2. [Google FLEURS Dataset](https://huggingface.co/datasets/google/fleurs)
3. [Hugging Face Transformers](https://huggingface.co/docs/transformers)
4. [Hugging Face Datasets](https://huggingface.co/docs/datasets)
5. [JiWER](https://github.com/jitsi/jiwer)

## Author

**Tahseen Raza**

- GitHub: [Raza313Tahseen](https://github.com/Raza313Tahseen)
- LinkedIn: [Tahseen Raza](https://linkedin.com/in/tahseen-raza-669937216)

---

*This project was developed as a practical exploration of Hindi Automatic Speech Recognition, transformer fine-tuning, and speech model evaluation.*
