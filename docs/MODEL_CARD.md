# Model card
Models: DCGAN (32 px, latent 128), convolutional VAE (beta 1.0), Stable Diffusion v1.5 (pretrained), small CNN classifier, fine-tuned GPT-2 small, BERT-base.

## Intended use
Classroom prototype: turns a customer's defect description into a refined prompt, a synthetic defect image and a CNN-predicted class. Not for real warranty or fraud decisions.

## Data
Bitext Customer Support (CC BY, synthetic English text), MVTec AD 5 categories (CC BY-NC-SA, non-commercial academic use only), plus my own sentences.

## Bias
Only 5 industrial object categories and one language. Bitext text is templated, not real customer speech. Good images outnumber defect images.

## Misuse
Generated defect photos could be used for refund fraud or false complaints. Outputs should be labelled as synthetic.

## Limitations
32 px hides small defects, few training images, binary labels, low-fidelity GAN/VAE samples, Stable Diffusion safety checker can blank outputs.

## Copy check and Twist 3
(add your numbers here)
