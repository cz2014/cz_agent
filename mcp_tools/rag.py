"""
RAG retrieval tools for PlanNode knowledge augmentation.
"""
import os
import uuid
import logging
from pathlib import Path
from typing import List, Dict, Any

# LangChain imports
from langchain_community.document_loaders import WebBaseLoader, PyPDFLoader, DirectoryLoader, BSHTMLLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, HumanMessage

from .core import ResultEnvelope
from .store import EvidenceStore
from agent.llm_factory import resolve_env_var
from agent.schemas import EvidenceSummary

# Module-level logger removed - now using workspace-aware instance logger in RAGRetriever.__init__


class RAGRetriever:
    """RAG retrieval system with Gemini embeddings and FAISS file-based storage."""

    def __init__(self, config: Dict[str, Any], workspace: str = None):
        """Initialize RAG retriever with configuration.

        Args:
            config: RAG configuration dict from llm_config.yaml
            workspace: Workspace directory for evidence storage
        """
        self.config = config
        self.workspace = workspace or os.environ.get('AGENT_WORKSPACE', '.')

        # Create workspace-aware logger to write to session.log
        workspace_name = Path(self.workspace).name
        self.logger = logging.getLogger(f"cz_agent.{workspace_name}.rag")

        # Extract config values
        self.reference_docs = config.get('reference_docs', [])

        # Initialize stores
        self.evidence_store = EvidenceStore(workspace)
        self._vectorstore = None

        # FAISS index persistence path (directory, not .pkl file)
        self._index_path = Path(self.workspace) / '.store' / 'faiss_index'

    def _get_config(self, *keys, config_file="llm_config.yaml"):
        """Get config value by nested keys, fail if not found.

        Args:
            *keys: Nested keys to traverse (e.g., "indexing", "chunk_size")
            config_file: Config file name for error messages

        Returns:
            The config value at the specified path

        Raises:
            KeyError: If any key in the path is not found

        Examples:
            self._get_config("indexing", "chunk_size")
            self._get_config("retrieval", "top_k")
            self._get_config("evidence_gate", "min_sources")
        """
        value = self.config
        key_path = []
        for key in keys:
            key_path.append(key)
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                path_str = " -> ".join(key_path)
                raise KeyError(
                    f"Configuration key '{path_str}' not found in {config_file}. "
                    f"Please verify your configuration file at profiles/{config_file}"
                )
        return value

    def ensure_index_ready(self) -> ResultEnvelope:
        """Ensure vector index is built and ready.

        Returns:
            ResultEnvelope with ok=True if ready, ok=False if indexing failed
        """
        # Check if FAISS index exists
        if self._index_path.exists():
            self.logger.info(f"[RAG] Index ready: FAISS index found at {self._index_path}")
            return ResultEnvelope(
                ok=True,
                data={"status": "ready"},
                warnings=[],
                errors=[],
                provenance={"tool": "RAGRetriever.ensure_index_ready"}
            )

        # Index not ready - build it
        self.logger.info("[RAG] Index not found. Building index...")
        return self._build_index()

    def _build_index(self) -> ResultEnvelope:
        """Build vector index from reference documents.

        Implementation of Part A from PlanRAG_light.md.

        Returns:
            ResultEnvelope with indexing results
        """
        # Get API key and embedding config ONCE at the top (needed by all branches)
        api_key_config = self._get_config('api_key')
        api_key = resolve_env_var(api_key_config)
        if not api_key:
            raise ValueError("EMBEDDING_API_KEY environment variable not set")

        embedding_model = self._get_config('indexing', 'embedding_model')
        output_dim = self._get_config('indexing', 'output_dimensionality')

        # Check if FAISS index already exists and is valid
        if self._index_path.exists():
            self.logger.info(f"[RAG] Found existing FAISS index at {self._index_path}, attempting to load...")
            try:
                # Create embedder for loading FAISS (uses RETRIEVAL_DOCUMENT task type)
                embedder = GoogleGenerativeAIEmbeddings(
                    model=embedding_model,
                    task_type="RETRIEVAL_DOCUMENT",
                    google_api_key=api_key,
                    output_dimensionality=output_dim
                )

                # Load existing FAISS index
                self._vectorstore = FAISS.load_local(
                    str(self._index_path),
                    embedder,
                    allow_dangerous_deserialization=True
                )

                self.logger.info("[RAG] Successfully loaded existing FAISS index, skipping rebuild")

                return ResultEnvelope(
                    ok=True,
                    data={"status": "loaded_existing"},
                    warnings=[],
                    errors=[],
                    provenance={"tool": "RAGRetriever._build_index"}
                )

            except Exception as e:
                self.logger.warning(f"[RAG] Failed to load existing index: {e}. Rebuilding from scratch...")
                # Fall through to rebuild logic below

        # A.1 - Load raw documents
        raw_docs = []
        for spec in self.reference_docs:
            doc_type = spec.get('type')

            if doc_type == 'url':
                path = spec.get('path')
                self.logger.info(f"[RAG] Loading URL: {path}")
                loader = WebBaseLoader(path)
                docs = loader.load()
                raw_docs.extend(docs)

            elif doc_type == 'pdf':
                path = spec.get('path')
                self.logger.info(f"[RAG] Loading PDF: {path}")
                loader = PyPDFLoader(path)
                docs = loader.load()
                raw_docs.extend(docs)

            elif doc_type == 'html_dir':
                path = spec.get('path')
                self.logger.info(f"[RAG] Loading HTML directory: {path}")
                loader = DirectoryLoader(
                    path,
                    glob="**/*.html",
                    loader_cls=BSHTMLLoader,
                    loader_kwargs={'bs_kwargs': {'features': 'html.parser'}}
                )
                docs = loader.load()
                raw_docs.extend(docs)

            else:
                raise ValueError(f"Unsupported document type: {doc_type!r}")

        self.logger.info(f"[RAG] Loaded {len(raw_docs)} raw documents")

        # A.2 - Normalize & split into chunks
        chunk_size = self._get_config('indexing', 'chunk_size')
        chunk_overlap = self._get_config('indexing', 'chunk_overlap')

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        chunks = splitter.split_documents(raw_docs)
        self.logger.info(f"[RAG] Split into {len(chunks)} chunks")

        # Hard truncation: only keep first batch_size chunks
        batch_size = self.config.get('indexing', {}).get('batch_size', None)
        if batch_size and len(chunks) > batch_size:
            self.logger.info(f"[RAG] Truncating from {len(chunks)} to {batch_size} chunks")
            chunks = chunks[:batch_size]

        # A.3 - Embed chunks using Gemini
        # (API key and config already retrieved at top of function)
        embedder = GoogleGenerativeAIEmbeddings(
            model=embedding_model,
            task_type="RETRIEVAL_DOCUMENT",
            google_api_key=api_key,
            output_dimensionality=output_dim
        )

        self.logger.info("[RAG] Embedding chunks...")

        # A.4 - Create FAISS store
        self.logger.info("[RAG] Creating FAISS vector store")

        self._vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=embedder
        )

        # A.5 - Persist FAISS index using native save
        self.logger.info(f"[RAG] Persisting FAISS index to {self._index_path}")
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        self._vectorstore.save_local(str(self._index_path))

        self.logger.info("[RAG] Index built and persisted successfully")

        return ResultEnvelope(
            ok=True,
            data={
                "status": "indexed",
                "doc_count": len(raw_docs),
                "chunk_count": len(chunks)
            },
            warnings=[],
            errors=[],
            provenance={"tool": "RAGRetriever._build_index"}
        )

    def retrieve(self, query: str, k: int = None) -> ResultEnvelope:
        """Retrieve relevant documents for query.

        Implementation of Part B from PlanRAG_light.md.

        Args:
            query: User query string
            k: Number of documents to retrieve (default from config)

        Returns:
            ResultEnvelope with results and metrics
        """
        # Ensure index is ready
        index_result = self.ensure_index_ready()
        if not index_result.ok:
            return index_result

        # Get k from config if not provided
        if k is None:
            k = self._get_config('retrieval', 'top_k')

        # B.1 - Lazy-load FAISS vectorstore
        if self._vectorstore is None:
            if not self._index_path.exists():
                raise FileNotFoundError(f"FAISS index not found at {self._index_path}. Run indexing first.")

            self.logger.info(f"[RAG] Loading FAISS index from {self._index_path}")

            # Get API key and config (needed for query embedder)
            api_key_config = self._get_config('api_key')
            api_key = resolve_env_var(api_key_config)
            if not api_key:
                raise ValueError("EMBEDDING_API_KEY environment variable not set")

            embedding_model = self._get_config('indexing', 'embedding_model')
            output_dim = self._get_config('indexing', 'output_dimensionality')

            # Create embedder for RETRIEVAL_QUERY task type
            embedder_query = GoogleGenerativeAIEmbeddings(
                model=embedding_model,
                task_type="RETRIEVAL_QUERY",
                google_api_key=api_key,
                output_dimensionality=output_dim
            )

            # Load FAISS index with query embedder
            self._vectorstore = FAISS.load_local(
                str(self._index_path),
                embedder_query,
                allow_dangerous_deserialization=True
            )

        # B.2 - Retrieve documents using FAISS similarity search
        self.logger.info(f"[RAG] Retrieving top-{k} documents for query: {query[:100]}...")
        results_with_scores = self._vectorstore.similarity_search_with_score(query, k=k)

        # B.3 - Package metrics (FAISS returns tuples of (Document, score))
        scores = [score for doc, score in results_with_scores]
        sources = [doc.metadata.get('source', 'unknown') for doc, score in results_with_scores]
        documents = [doc for doc, score in results_with_scores]

        # Add scores to document metadata for consistency with other parts of the code
        for doc, score in results_with_scores:
            doc.metadata['score'] = float(score)

        metrics = {
            "k_requested": k,
            "k_returned": len(documents),
            "best_distance": min(scores) if scores else float('inf'),
            "unique_sources": len(set(sources))
        }

        self.logger.info(f"[RAG] Retrieved {len(documents)} documents. Best distance: {metrics['best_distance']:.3f}")

        return ResultEnvelope(
            ok=True,
            data={
                "results": documents,
                "metrics": metrics,
                "query": query
            },
            warnings=[],
            errors=[],
            provenance={"tool": "RAGRetriever.retrieve"}
        )

    def evidence_gate(self, retrieval_result: Dict, llm, background_messages=None) -> Dict[str, Any]:
        """Evaluate retrieval quality with binary success/failure decision.

        Implementation of Part C from PlanRAG_light.md with LLM-generated summaries.

        Args:
            retrieval_result: Output from retrieve() function
            llm: LLM instance from caller (for generating summaries)
            background_messages: Optional conversation history providing context about
                the project and user's question. List of LangChain BaseMessage objects
                (SystemMessage, HumanMessage, AIMessage). Defaults to None (empty context).

        Returns:
            Dict matching EvidenceResult schema: outcome, evidence_keys,
            evidence_summary, response, run_id (on success)
        """
        results = retrieval_result.get('results', [])
        metrics = retrieval_result.get('metrics', {})
        query = retrieval_result.get('query', '')

        # C.1 - Heuristic quality checks
        min_sources = self._get_config('evidence_gate', 'min_sources')
        max_distance_threshold = self._get_config('evidence_gate', 'max_distance_threshold')

        # Binary decision logic (no retry)
        if metrics['k_returned'] == 0:
            # No results - failure
            return {
                "outcome": "failure",
                "evidence_keys": [],
                "evidence_summary": "No results",
                "response": "No relevant documents found. Consider refining your query."
            }

        elif (metrics['unique_sources'] >= min_sources and
              metrics['best_distance'] <= max_distance_threshold):
            # Success criteria met
            outcome = "success"
        else:
            # Quality too low - failure
            return {
                "outcome": "failure",
                "evidence_keys": [],
                "evidence_summary": f"{metrics['k_returned']} low-quality results",
                "response": f"Retrieved {metrics['k_returned']} documents but quality below threshold."
            }

        # C.2 - Handle success: store evidence with LLM-generated summaries
        max_evidence = self._get_config('evidence_gate', 'max_evidence')
        top_results = results[:max_evidence]

        # Generate unique run_id for this retrieval cycle
        run_id = str(uuid.uuid4())

        # Load full LLM config for summarization prompt
        from agent.llm_factory import load_config
        full_config = load_config("profiles/llm_config.yaml")
        summarization_prompt = full_config.get('system_prompts', {}).get('evidence_summarization_prompt', '')

        if not summarization_prompt:
            raise KeyError("Missing 'system_prompts -> evidence_summarization_prompt' in profiles/llm_config.yaml")

        # Build chunks context for LLM
        chunks_text = []
        for i, doc in enumerate(top_results):
            source = doc.metadata.get('source', 'unknown')
            score = doc.metadata.get('score', 'unknown')
            score_str = f"{score:.4f}" if isinstance(score, (int, float)) else str(score)
            chunks_text.append(f"Chunk {i+1} [Source: {source}, Score: {score_str}]:\n{doc.page_content}\n")

        chunks_context = "\n".join(chunks_text)

        # Prepare messages for LLM
        # Use clear markers matching the prompt terminology
        messages = [
            SystemMessage(content=summarization_prompt),
        ]

        # Add background context if provided
        if background_messages:
            messages.extend(background_messages)

        messages.extend([
            HumanMessage(content=f"[USER QUERY]:\n{query}"),
            HumanMessage(content=f"[RETRIEVED CHUNKS]:\n{chunks_context}")
        ])

        # Call LLM with structured output
        self.logger.info(f"[RAG] Generating summary for {len(top_results)} chunks via LLM...")
        structured_llm = llm.with_structured_output(EvidenceSummary)
        summaries = structured_llm.invoke(messages)

        # Log collective summary for debugging
        self.logger.info(f"[RAG] Collective summary: {summaries.collective_summary}")
        self.logger.info(f"[RAG] Relevance decision: has_relevant_info={summaries.has_relevant_info}")

        # Check if evidence is actually relevant
        if not summaries.has_relevant_info:
            self.logger.info("[RAG] Evidence marked as irrelevant by LLM. Skipping storage.")
            return {
                "outcome": "failure",
                "evidence_keys": [],
                "evidence_summary": "",
                "response": f"Retrieved documentation for query '{query}' contained no information relevant to your question. Do not query with the same question again."
            }

        # Store evidence records (summary_text empty - only collective summary used)
        evidence_keys = []
        for i, doc in enumerate(top_results):
            key_id = str(uuid.uuid4())

            evidence_record = {
                'key_id': key_id,
                'run_id': run_id,
                'query': query,
                'doc_id': doc.metadata.get('doc_id', f'doc_{i}'),
                'source': doc.metadata.get('source', 'unknown'),
                'chunk_index': i,
                'score': doc.metadata.get('score', 0.0),
                'summary_text': '',
                'raw_text': doc.page_content
            }

            self.evidence_store.store_evidence(evidence_record)
            evidence_keys.append(key_id)

        # Store collective summary
        self.evidence_store.store_collective_summary(
            run_id=run_id,
            query=query,
            summary_text=summaries.collective_summary
        )

        self.logger.info(f"[RAG] Stored {len(evidence_keys)} evidence records with run_id={run_id}")

        return {
            "outcome": outcome,
            "evidence_keys": evidence_keys,
            "evidence_summary": summaries.collective_summary,
            "response": f"Retrieved {len(top_results)} relevant documents from documentation.",
            "run_id": run_id
        }
