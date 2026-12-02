# Product-Defect Support Ticket Assistant
ESE Assessment A: Applied Generative AI Mini Project (MDS510A-5), M.Sc. Data Science.

Domain: Customer Service. Text source: Bitext Customer Support dataset (CC BY).
Images: MVTec AD, 5 categories (bottle, cable, capsule, hazelnut, metal_nut), CC BY-NC-SA, non-commercial academic use only.

## Personal parameters
| Parameter | Value |
|---|---|
| Seed (R = 8308) | 8308 |
| Top-k | 10 |
| Fine-tune learning rate | 3e-5 |
| Image resolution | 32 px |
| GAN latent dim | 128 |
| VAE beta | 1.0 |
| Twist | 3: add 200 DCGAN images of the smallest class to the CNN training data |
| Diffusion T / schedule | 250 / cosine |
| Training images N | 1200 |

## Repository layout
- `notebooks/Applied_GenAI_Mini_Project.ipynb`: the full runnable Colab notebook (T4 GPU)
- `src/`: the notebook code split by section, for reading
- `data/own_sentences.txt`: 50+ sentences written by me, kept separate from Bitext
- `results/`: generated image prompts and outputs
- `docs/MODEL_CARD.md`, `AI_USE.md`: model card and AI-use declaration

## How to run
Open the notebook in Google Colab, set Runtime to T4 GPU, and Run all.
All datasets and pretrained models are downloaded by the code. No dataset images are stored in this repository.

## Secrets
No API or Hugging Face tokens are stored in this repository.
