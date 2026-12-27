import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

# 1. Charger la clé API depuis le fichier .env
load_dotenv()

# Configuration de la page Streamlit
st.set_page_config(
    page_title="DocuMind AI — Assistant PDF",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>
    /* Cacher le menu et le footer Streamlit par défaut */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Arrondir les bulles de chat */
    [data-testid="stChatMessage"] {
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 0.75rem;
        border: 1px solid #334155;
    }
    
    /* Styliser le titre principal */
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #6366F1, #38BDF8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #94A3B8;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">DocuMind AI — Assistant PDF</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Analyse de documents PDF par IA</div>', unsafe_allow_html=True)
# --- Initialisation de la mémoire de la session ---
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Barre latérale : Upload du PDF ---
with st.sidebar:
    st.header("1. Importer ton document")
    uploaded_file = st.file_uploader("Choisis un fichier PDF", type=["pdf"])

    if uploaded_file and st.button("Indexer le PDF"):
        with st.spinner("Lecture et indexation du PDF en cours..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            try:
                # ÉTAPE A : Charger le PDF
                loader = PyPDFLoader(tmp_path)
                documents = loader.load()

                # ÉTAPE B : Découper le texte en morceaux (chunks)
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )
                chunks = text_splitter.split_documents(documents)

                # ÉTAPE C : Transformer les chunks en vecteurs et les stocker dans FAISS
                embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
                st.session_state.vector_store = FAISS.from_documents(chunks, embeddings)
                st.session_state.messages = []

                st.success(f"PDF indexé ! ({len(chunks)} passages créés)")
            finally:
                os.remove(tmp_path)

# --- Zone principale : Interface de Chat ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question := st.chat_input("Pose une question sur ton PDF..."):
    if st.session_state.vector_store is None:
        st.warning("Commence par importer et indexer un fichier PDF dans la barre de gauche.")
    else:
        # Afficher la question de l'utilisateur
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # ÉTAPE D : Recherche dans FAISS + Génération de la réponse avec Gemini
        with st.chat_message("assistant"):
            with st.spinner("Recherche dans le document..."):
                docs = st.session_state.vector_store.similarity_search(question, k=3)
                context = "\n\n---\n\n".join([doc.page_content for doc in docs])

                prompt = ChatPromptTemplate.from_template(
                    """Tu es un assistant utile qui répond aux questions en te basant UNIQUEMENT sur le contexte ci-dessous.
Si la réponse ne se trouve pas dans le contexte, dis simplement que tu ne trouves pas l'information dans le document.

Contexte :
{context}

Question : {question}
Réponse :"""
                )

                llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.2)
                chain = prompt | llm
                response = chain.invoke({"context": context, "question": question})

                if isinstance(response.content, list):
                    answer = "".join(
                        block["text"] for block in response.content
                        if isinstance(block, dict) and block.get("type") == "text"
                    )
                else:
                    answer = response.content

                st.markdown(answer)

                # Afficher les sources (numéros de pages et extraits)
                with st.expander("Voir les sources utilisées"):
                    for i, doc in enumerate(docs, 1):
                        page_num = doc.metadata.get("page", "?")
                        if isinstance(page_num, int):
                            page_num += 1
                        st.markdown(f"**Source {i} (Page {page_num}) :**")
                        st.caption(doc.page_content)

                # Sauvegarder la réponse dans l'historique
                st.session_state.messages.append({"role": "assistant", "content": answer})
if st.session_state.vector_store and not st.session_state.messages:
    st.info("Votre document est prêt ! Essayez une de ces questions :")
    col1, col2, col3 = st.columns(3)
    if col1.button("📝 Résume ce document"):
        suggested = "Fais-moi un résumé clair et structuré de ce document."
    elif col2.button("💡 Quels sont les points clés ?"):
        suggested = "Quels sont les points clés ou informations principales à retenir ?"
    elif col3.button("💰 Chiffres ou dates importants"):
        suggested = "Quels sont les chiffres, coûts ou dates importants mentionnés ?" 
st.markdown("""
<style>
    /* Masquer la barre du haut (Fork, GitHub, menu) */
    header[data-testid="stHeader"] {
        display: none;
    }
    [data-testid="stToolbar"] {
        display: none;
    }
    /* Masquer le footer Streamlit */
    footer {
        display: none;
    }
</style>
""", unsafe_allow_html=True)               