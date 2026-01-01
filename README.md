> clic ctrl + shift + v for document readability

#----------------------------------for Conda users------------------------------------

make sure that you have at least Python version 3.8 and conda environement (miniconda3). 


After you have installed conda, close any open terminals you might have. Then open a new terminal and run the following command:

## 1. Create an environment with dependencies specified in env.yml:
    conda env create -f env.yml

## 2. Activate the new environment:
    conda activate week3
    
## 3. Inside the new environment, install IPython kernel so we can use this environment in jupyter notebook: 
 
    python -m ipykernel install --user --name week3


## 4. With the above done you should be able to get underway by typing:

    jupyter notebook TP_Week3.ipynb

## To deactivate an active environment, use
    conda deactivate


#----------------------------------for python only------------------------------------

# Setup (pyenv + venv + Kernel)
#### Create a virtual environment (venv)
```bash
# Inside your project folder
python -m venv .venv

# Activate it
# Windows
.\.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

```
#### Install Jupyter and required libraries
```bash
pip install --upgrade pip
pip install jupyter ipykernel 
pip install -r requirements.txt
```
#### Register this venv as a Jupyter kernel
```bash
python -m ipykernel install --user --name myproject --display-name "Python 3.11 (.venv)"
```
#### Or run it in browser
```bash
# run in terminal after activation of .venv
jupyter notebook
```