#!/bin/bash
set -e

# Crée le dossier de configuration Streamlit (évite erreurs de droits)
mkdir -p $HOME/.streamlit
export STREAMLIT_HOME=$HOME/.streamlit


if [ "$1" = "notebook" ]; then
    # Lancement de JupyterLab (sans token, pratique pour Codespaces)
    exec jupyter lab \
        --notebook-dir=/workspaces/${LOCAL_WS_BASENAME} \
        --ip=0.0.0.0 \
        --port=8888 \
        --no-browser \
        --ServerApp.token='' \
        --ServerApp.allow_origin='*' \
        --ServerApp.allow_remote_access=True

elif [ "$1" = "streamlit" ]; then
    # Si app.py existe dans le dépôt Hugging Face cloné
    if [ -f /workspaces/${LOCAL_WS_BASENAME}/my_2de_test_app/src-hfs/app.py ]; then
    APP_PATH=/workspaces/${LOCAL_WS_BASENAME}/my_2de_test_app/src-hfs/app.py
elif [ -f /workspaces/${LOCAL_WS_BASENAME}/src-git/streamlit_app.py ]; then
    APP_PATH=/workspaces/${LOCAL_WS_BASENAME}/src-git/streamlit_app.py

    else
        echo "Aucun app.py trouvé — vérifie tes chemins."
        exit 1
    fi

    echo "✅ Lancement de Streamlit depuis $APP_PATH"
    exec streamlit run "$APP_PATH" \
        --server.port=8501 \
        --server.address=0.0.0.0

else
    echo "Usage: $0 {notebook|streamlit}"
    exit 1
fi

