import sys
import os
import time
from pathlib import Path

# ── CRITICAL: Set these BEFORE importing transformers/streamlit ──────────────
# Prevents Streamlit file watcher from scanning thousands of transformers models
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Ensure project root is in path for imports
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# Enable UTF-8 encoding for standard output and error on Windows to prevent crashes
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from dotenv import load_dotenv
load_dotenv()

import streamlit as st

# Core imports
from modules.web_search        import web_search
from modules.content_retrieval import retrieve_and_index
from modules.rag_summariser    import summarise, multi_perspective_research, get_llm
from modules.citations         import CitationTracker
from modules.cache             import cache_get, cache_set, cache_stats, cache_clear


# ─────────────────────────────────────────────────────────────────────────────
# Cached resource loaders (only run ONCE, not on every Streamlit rerun)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading LLM connection...")
def load_llm():
    """Cache the LLM object so it is only created once."""
    return get_llm(streaming=False)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Custom CSS & Theming
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Dark Glassmorphism Styling
st.markdown("""
<style>
    /* Global Imports */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Plus+Jakarta+Sans:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* Gradient Title and Headers */
    .gradient-text {
        background: linear-gradient(135deg, #a5b4fc 0%, #6366f1 50%, #4f46e5 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }
    
    .subtitle-text {
        color: #94a3b8;
        font-size: 1.15rem;
        margin-bottom: 2rem;
        font-weight: 300;
    }

    /* Cards */
    .research-card {
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        backdrop-filter: blur(10px);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .research-card:hover {
        border-color: rgba(99, 102, 241, 0.3);
    }
    
    /* Custom Badges */
    .metric-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 8px;
        margin-bottom: 8px;
    }
    
    .badge-cache {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    
    .badge-live {
        background-color: rgba(59, 130, 246, 0.15);
        color: #60a5fa;
        border: 1px solid rgba(59, 130, 246, 0.3);
    }

    /* References styling */
    .ref-item {
        padding: 12px 16px;
        border-left: 3px solid #6366f1;
        background: rgba(99, 102, 241, 0.03);
        margin-bottom: 10px;
        border-radius: 0 8px 8px 0;
        font-size: 0.9rem;
    }
    
    .ref-link {
        color: #60a5fa !important;
        text-decoration: none;
    }
    .ref-link:hover {
        text-decoration: underline;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# 2. Sidebar Navigation & Configurations
# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.markdown("<h2 style='font-family: Outfit; font-weight: 800;'>⚙️ Settings</h2>", unsafe_allow_html=True)

# API Token status Check
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
if not hf_token or hf_token.startswith("your_"):
    st.sidebar.warning("⚠️ HUGGINGFACEHUB_API_TOKEN is not configured! Check your .env file.")
else:
    st.sidebar.success("🔑 API Token Loaded Successfully")

# Engine Selection
search_engine = st.sidebar.selectbox(
    "Search Engine",
    options=["duckduckgo", "serpapi", "bing"],
    index=0,
    help="DuckDuckGo is free and does not require credentials. SerpAPI and Bing require API keys in your .env file."
)

# Results slider
max_results = st.sidebar.slider(
    "Max Search Results",
    min_value=1,
    max_value=10,
    value=5,
    help="Number of web results to query and analyze."
)

# Cache Toggle
use_cache = st.sidebar.checkbox(
    "Enable Cache",
    value=True,
    help="Check to read/write from local query cache. Speeds up repeat research."
)

# Cache Actions
st.sidebar.markdown("---")
st.sidebar.markdown("<h3 style='font-family: Outfit;'>📦 Cache Manager</h3>", unsafe_allow_html=True)
c_stats = cache_stats()
st.sidebar.write(f"📁 Valid Entries: `{c_stats['valid']}`")
st.sidebar.write(f"💾 Cache Size: `{c_stats['size_kb']} KB`")

if st.sidebar.button("Clear Cache", type="secondary"):
    count = cache_clear()
    st.sidebar.success(f"Cleared {count} cache file(s)!")
    time.sleep(1)
    st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# 3. Main Dashboard UI
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<h1 class='gradient-text'>🔬 AI Research Assistant</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle-text'>An autonomous RAG-powered pipeline that searches, scrapes, retrieves, and synthesizes answers with APA citations.</p>", unsafe_allow_html=True)

# Tabs
tab_search, tab_help = st.tabs(["🔍 Perform Research", "📖 User Guide"])

with tab_search:
    # Query input
    query = st.text_input(
        "Enter your research query:",
        placeholder="e.g. What is retrieval augmented generation (RAG)?",
        key="query_input"
    )
    
    # Mode selection
    mode = st.radio(
        "Choose Research Mode:",
        options=["Standard RAG Summary", "Multi-Perspective Analysis"],
        horizontal=True,
        help="Standard RAG returns a synthesis from retrieved pages. Multi-Perspective runs 4 parallel analysis steps (Scientific, Practical, Critical, Future)."
    )

    if st.button("Generate Research Report", type="primary", use_container_width=True) and query.strip():
        # Setup run properties
        start_time = time.time()
        mode_val = "rag" if mode == "Standard RAG Summary" else "multi"
        cache_ns = f"{mode_val}_{search_engine}"
        
        # 3.1 Check Cache First
        cached_result = None
        if use_cache:
            cached_result = cache_get(query, namespace=cache_ns)
            
        if cached_result:
            st.markdown(
                "<span class='metric-badge badge-cache'>⚡ Cache HIT — Instant Result</span>", 
                unsafe_allow_html=True
            )
            result = cached_result
        else:
            st.markdown(
                "<span class='metric-badge badge-live'>🚀 Live Research Querying</span>", 
                unsafe_allow_html=True
            )
            
            # Setup Progress Steps Container
            with st.status("Executing Research Pipeline...", expanded=True) as status:
                # STEP 1: Web Search
                status.update(label="Step 1: Performing web search...", state="running")
                results = web_search(query, max_results=max_results, engine=search_engine)
                
                if not results:
                    status.update(label="Failed at Web Search", state="error")
                    st.error("No search results returned. Check your internet connection or credentials.")
                    st.stop()
                
                # Show results in progress logs
                status.write(f"✓ Found {len(results)} search results.")
                
                # Setup Citation Tracker
                tracker = CitationTracker()
                for r in results:
                    tracker.add(title=r["title"], url=r["url"], snippet=r["snippet"])
                
                # STEP 2: Content Retrieval & Indexing
                status.update(label="Step 2: Downloading content & indexing into ChromaDB...", state="running")
                urls = [r["url"] for r in results]
                vector_store = retrieve_and_index(urls)
                
                if not vector_store:
                    status.write("⚠ Warning: No content indexed. RAG will run without context.")
                else:
                    status.write("✓ Successfully built local ChromaDB vector store.")
                    
                # STEP 3: RAG Synthesis
                status.update(label="Step 3: Generating research report via HuggingFace LLM...", state="running")
                try:
                    llm = load_llm()
                except EnvironmentError as err:
                    status.update(label="Failed at LLM Setup", state="error")
                    st.error(str(err))
                    st.stop()
                
                output = {}
                if mode_val == "multi":
                    output = multi_perspective_research(query, vector_store, llm=llm)
                else:
                    output = summarise(query, vector_store, llm=llm)
                    
                # STEP 4: Citations & Output Assembly
                status.update(label="Step 4: Formulating citations...", state="running")
                ref_list = tracker.reference_list()
                
                elapsed = round(time.time() - start_time, 2)
                result = {
                    **output,
                    "citations":  tracker.get_all(),
                    "references": ref_list,
                    "metadata": {
                        "engine":       search_engine,
                        "mode":         mode_val,
                        "results_used": len(results),
                        "elapsed_sec":  elapsed,
                    },
                }
                
                # Save Cache
                if use_cache:
                    cache_set(query, result, namespace=cache_ns)
                    
                status.update(label=f"Done in {elapsed}s!", state="complete", expanded=False)
        
        # 3.2 Render Results
        st.markdown("---")
        
        # Main content area
        if mode_val == "rag":
            st.markdown("### 📝 Research Summary")
            st.markdown(
                f"<div class='research-card'>{result.get('summary', 'No summary generated.')}</div>", 
                unsafe_allow_html=True
            )
        else:
            st.markdown("### 🎭 Multi-Perspective Report")
            perspectives = result.get("perspectives", {})
            
            p_tabs = st.tabs(list(perspectives.keys()))
            for i, (p_name, p_text) in enumerate(perspectives.items()):
                with p_tabs[i]:
                    st.markdown(
                        f"<div class='research-card'>{p_text}</div>", 
                        unsafe_allow_html=True
                    )
                    
        # Citations Section
        st.markdown("### 📚 References (APA 7th Edition)")
        with st.expander("Show Referenced Sources", expanded=True):
            refs = result.get("citations", [])
            if not refs:
                st.write("No references cited.")
            else:
                for idx, r in enumerate(refs, 1):
                    # Compute domain from url
                    from urllib.parse import urlparse
                    domain = urlparse(r['url']).netloc
                    
                    st.markdown(
                        f"<div class='ref-item'><strong>[{idx}] {r['title']}</strong><br>"
                        f"<em>Source: {domain}</em> — <a href='{r['url']}' target='_blank' class='ref-link'>{r['url']}</a></div>",
                        unsafe_allow_html=True
                    )
                    
        # Metadata / Stats Footer
        meta = result.get("metadata", {})
        if meta:
            st.info(
                f"⏱️ **Execution Time**: {meta.get('elapsed_sec', 'N/A')} seconds | "
                f"🔌 **Search Engine**: {meta.get('engine', 'N/A')} | "
                f"📄 **Sources Scraped**: {meta.get('results_used', 'N/A')}"
            )

with tab_help:
    st.markdown("""
    ### About the AI Research Assistant
    This application utilizes a complete, automated RAG (Retrieval-Augmented Generation) pipeline:
    
    1. **Web Search**: Queries public search engines for the topic.
    2. **Retrieval**: Automatically scrapes the resulting web pages to obtain raw HTML content.
    3. **Indexing**: Uses local sentence-transformers model `all-MiniLM-L6-v2` to embed text and index it into a persistent ChromaDB database.
    4. **RAG Summarization**: Formulates a detailed instruction prompt, finds relevant context chunks inside ChromaDB, and passes it to the `facebook/bart-large-cnn` model via the HuggingFace Inference API.
    5. **Citation System**: Deduplicates URLs and structures output in strict APA referencing style.
    
    ### How to choose Research Modes:
    * **Standard RAG Summary**: Good for general questions where you want a unified answer.
    * **Multi-Perspective Analysis**: Evaluates a topic from four specific standpoints: Scientific/Technical, Practical Applications, Limitations/Criticisms, and Future Trends. Highly recommended for comprehensive research papers.
    """)
