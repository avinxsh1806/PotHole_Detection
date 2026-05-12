import json
import re

def markdown_to_ipynb(md_file_path, ipynb_file_path):
    with open(md_file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Split the content by markdown code blocks
    parts = re.split(r'(```python\n.*?\n```)', content, flags=re.DOTALL)
    
    cells = []
    
    for part in parts:
        if part.startswith('```python'):
            # Code cell
            code_content = part[10:-4] # Remove ```python\n and \n```
            # Split into lines and keep newlines
            lines = [line + '\n' for line in code_content.split('\n')]
            if lines and lines[-1] == '\n':
                lines = lines[:-1]
            if lines and lines[-1].endswith('\n'):
                lines[-1] = lines[-1][:-1] # Remove last newline
                
            cells.append({
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": lines
            })
        else:
            # Markdown cell
            md_content = part.strip()
            if md_content:
                lines = [line + '\n' for line in md_content.split('\n')]
                if lines and lines[-1].endswith('\n'):
                    lines[-1] = lines[-1][:-1]
                cells.append({
                    "cell_type": "markdown",
                    "metadata": {},
                    "source": lines
                })
                
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {
                "provenance": []
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "cells": cells
    }

    with open(ipynb_file_path, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=2)
        
if __name__ == '__main__':
    markdown_to_ipynb('Colab_Training_Guide.md', 'Pothole_Training_Colab.ipynb')
    print("Notebook successfully generated: Pothole_Training_Colab.ipynb")
