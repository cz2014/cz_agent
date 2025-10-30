"""
Build RAG vector index from reference documents.

This script demonstrates how to build a FAISS vector index from HTML documentation
using the RAG system. It can be used standalone to pre-build or rebuild indices.
"""
import os
import sys
from pathlib import Path
import yaml

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# CONFIGURATION
CONFIG_PATH = "/Users/cz/Work/cz_agent/profiles/llm_config.yaml"

# WORKSPACE = "/Users/cz/Work/cz_agent/.ref/vaspwiki/"
# REFERENCE_DOCS = [
#     {
#         'name': 'VASP wiki of INCAR',
#         'type': 'html_dir',
#         'path': '/Users/cz/Work/vaspwiki_offline/vasp_incar',
#         'description': 'VASP wiki documentation only for INACR parameters; use when you need specific parameter definitions, data types, or allowed values in INCAR'
#     }
# ]

# WORKSPACE = "/Users/cz/Work/cz_agent/.ref/vaspwiki_U/"
# REFERENCE_DOCS = [
#     {
#         'name': 'VASP wiki of INCAR',
#         'type': 'html_dir',
#         'path': '/Users/cz/Work/vaspwiki_offline/vasp_incar',
#         'description': 'VASP wiki documentation only for INACR parameters; use when you need specific parameter definitions, data types, or allowed values in INCAR'
#     },
#     {
#         'name': 'UTe2 paper with DFT+U',
#         'type': 'pdf',
#         'path': '/Users/cz/Work/cz_agent/.ref/Shishidou_2020.pdf',
#         'description': 'This paper includes an example for DFT+U calculation for UTe2, use this paper to find recommended U value.'
#     }
# ]

# WORKSPACE = "/Users/cz/Work/cz_agent/.ref/vaspwiki_sg/"
# REFERENCE_DOCS = [
#     {
#         'name': 'VASP wiki of INCAR',
#         'type': 'html_dir',
#         'path': '/Users/cz/Work/vaspwiki_offline/vasp_incar',
#         'description': 'VASP wiki documentation only for INACR parameters; use when you need specific parameter definitions, data types, or allowed values in INCAR'
#     },
#     {
#         'name': 'slow-growth calculation INCAR',
#         'type': 'url',
#         'path': 'https://www.vasp.at/wiki/index.php/Slow-growth_approach_calculations',
#         'description': 'This web page explain how to choose parameters in INCAR for slow-growth calculatoins.'
#     },
#     {
#         'name': 'ICONST setting',
#         'type': 'url',
#         'path': 'https://vasp.at/wiki/ICONST',
#         'description': 'This web page include how to set up constrain for slow-growth calculatoin for ICONST file'
#     },
# ]

# WORKSPACE = "/Users/cz/Work/cz_agent/.ref/QEPWinput/"
# REFERENCE_DOCS = [
#     {
#         'name': 'QE pw.x input documentation',
#         'type': 'url',
#         'path': 'https://www.quantum-espresso.org/Doc/INPUT_PW.html',
#         'description': 'Technical details about QE pw.x input parameters; use when you need specific parameter definitions, data types, or allowed values.'
#     }
# ]

WORKSPACE = "/Users/cz/Work/cz_agent/.ref/LAMMPS/"
REFERENCE_DOCS = [
    {
        'name': 'LAMMPS Manual',
        'type': 'pdf',
        'path': '/Users/cz/Work/lammps_manual/Manual.pdf',
        'description': 'Technical details about LAMMPS parameters; use when you need specific parameter definitions, data types, or allowed values related to LAMMPS software.'
    }
]

def main():
    """Build RAG index from configured reference documents."""
    from agent.llm_factory import load_config
    from mcp_tools.rag import RAGRetriever

    print("=" * 70)
    print("RAG Index Builder")
    print("=" * 70)

    # Load base configuration
    print(f"\n1. Loading base configuration from: {CONFIG_PATH}")
    base_config = load_config(CONFIG_PATH)

    # Replace reference_docs section
    print(f"\n2. Replacing rag.reference_docs with custom configuration:")
    for doc in REFERENCE_DOCS:
        print(f"   - {doc['name']} ({doc['type']})")
        if doc['type'] == 'html_dir':
            print(f"     Directory: {doc['path']}")

    base_config['rag']['reference_docs'] = REFERENCE_DOCS

    # Save modified config to workspace/profiles
    workspace_path = Path(WORKSPACE)
    profiles_dir = workspace_path / 'profiles'
    profiles_dir.mkdir(parents=True, exist_ok=True)
    modified_config_path = profiles_dir / 'llm_config.yaml'

    print(f"\n3. Saving modified config to: {modified_config_path}")
    with open(modified_config_path, 'w') as f:
        yaml.dump(base_config, f, default_flow_style=False, sort_keys=False)

    # Initialize RAG retriever
    print(f"\n4. Initializing RAGRetriever with workspace: {WORKSPACE}")
    rag_config = base_config['rag']
    retriever = RAGRetriever(rag_config, workspace=WORKSPACE)

    # Build index
    print("\n5. Building FAISS index from reference documents...")
    print("   (This may take a few minutes depending on document count)")
    result = retriever.ensure_index_ready()

    # Report results
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)

    if result.ok:
        status = result.data.get('status')
        print(f"Status: {status}")

        if status == 'indexed':
            doc_count = result.data.get('doc_count', 'N/A')
            chunk_count = result.data.get('chunk_count', 'N/A')
            print(f"Documents loaded: {doc_count}")
            print(f"Chunks created: {chunk_count}")
        elif status == 'loaded_existing':
            print("Existing index was loaded (no rebuild needed)")
        elif status == 'ready':
            print("Index already exists and is ready")

        index_path = retriever._index_path
        print(f"Index location: {index_path}")

        print("\nIndex build successful!")
    else:
        print("Status: FAILED")
        print(f"Errors: {result.errors}")
        sys.exit(1)

    print("=" * 70)


if __name__ == "__main__":
    main()
