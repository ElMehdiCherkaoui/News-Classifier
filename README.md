# AG News NLP Classification

## Project Objective

Automatically classify news articles into four categories:

- World
- Sports
- Business
- Sci/Tech

## Dataset

https://huggingface.co/datasets/SetFit/ag_news

## Technologies

- Python
- Pandas
- Scikit-learn
- TensorFlow / Keras
- Gensim Word2Vec
- Streamlit
- Jupyter Notebook

## Team

### Developer 1

- Email: cherkaouim451@gmail.com
- Dataset acquisition and preparation
- Keras Embedding models
- CBOW classification experiments
- Model export

### Developer 2

- EDA and text normalization
- Word2Vec CBOW and Skip-Gram
- Skip-Gram classification experiments
- Evaluation and Streamlit

## Working Notebooks

- 01_dev1_keras.ipynb
- 02_dev2_word2vec.ipynb
- 03_shared_integration.ipynb

## Installation - Windows

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Start Jupyter

```powershell
jupyter lab
```

## Start Streamlit

```powershell
streamlit run app/streamlit_app.py
```

## Git Workflow

- main: stable final delivery
- dev: shared integration
- feature/dev1-keras: Developer 1
- feature/dev2-word2vec: Developer 2

All feature branches must be merged into dev using pull requests.