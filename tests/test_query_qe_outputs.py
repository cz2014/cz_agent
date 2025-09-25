#!/usr/bin/env python3
"""
Comprehensive test for query_qe_outputs function.
Tests all 3 tiers: database lookup, path-based XML extraction, and raw XML return.
"""

import os
import shutil
import tempfile
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from mcp_tools.qe import collect_xml_outputs, query_qe_outputs
from mcp_tools.store import QEOutputStore


def setup_test_workspace():
    """Setup temporary workspace with MoS2 XML file."""
    # Create temporary directory for testing
    test_workspace = Path(tempfile.mkdtemp(prefix="test_qe_query_"))
    print(f"Created test workspace: {test_workspace}")

    # Clean any existing data
    if (test_workspace / ".store").exists():
        shutil.rmtree(test_workspace / ".store")

    # Copy MoS2 XML file to test workspace
    source_xml = Path(__file__).parent.parent / ".ref" / "db_save" / "MoS2.save" / "data-file-schema.xml"

    # Create MoS2.save directory in test workspace
    mos2_save_dir = test_workspace / "MoS2.save"
    mos2_save_dir.mkdir(exist_ok=True)

    # Copy XML file
    dest_xml = mos2_save_dir / "data-file-schema.xml"
    shutil.copy2(source_xml, dest_xml)
    print(f"Copied XML file to: {dest_xml}")

    # Set workspace environment variable
    os.environ['AGENT_WORKSPACE'] = str(test_workspace)
    print(f"Set AGENT_WORKSPACE to: {test_workspace}")

    return test_workspace


def cleanup_workspace(workspace):
    """Clean up temporary workspace."""
    if workspace.exists():
        shutil.rmtree(workspace)
        print(f"Cleaned up workspace: {workspace}")


def test_tier1_database_lookup():
    """Test Tier 1: Database column lookup for predefined properties."""
    print("\n" + "="*60)
    print("TIER 1: Database Lookup Tests")
    print("="*60)

    # Test predefined properties that should be in database
    test_cases = [
        ("total_energy", "hartree", "Total energy from database"),
        ("converged", "boolean", "Convergence status"),
        ("fermi_energy", "eV", "Fermi energy level"),
        ("atomic_symbols", None, "Element symbols list"),
        ("pressure", "kbar", "Pressure from stress tensor"),
    ]

    for key, expected_unit, description in test_cases:
        print(f"\nTesting: {description}")
        print(f"  Key: {key}")

        result = query_qe_outputs("main", key)
        assert result.ok, f"Query failed: {result.errors}"

        main_result = result.data['results']['main']

        # Check if we got an error (property not extractable)
        if 'error' in main_result:
            print(f"  Not found: {main_result['error']}")
            print(f"  (Property may not be available in this calculation)")
            continue

        assert 'value' in main_result, f"No value found for {key}"

        value = main_result['value']
        description = main_result.get('description', 'N/A')

        print(f"  Value: {value}")
        print(f"  Description: {description}")

        if value is not None and expected_unit:
            assert expected_unit in description, f"Expected unit {expected_unit} in description, got {description}"

        # Check that it came from database (no 'source' field for db lookups)
        assert 'source' not in main_result, f"Should be from database, but has source: {main_result.get('source')}"

        print(f"  ✓ Successfully retrieved from database")

    # Test array properties with shape info
    print("\n\nTesting array properties with shape info:")

    array_props = [
        ("cell_parameters", "bohr", [3, 3]),
        ("forces", "Ry/bohr", None),  # Shape varies with atoms
        ("eigenvalues", "hartree", None),  # Shape varies with k-points and bands
    ]

    for key, expected_unit, expected_shape in array_props:
        print(f"\nTesting: {key}")

        result = query_qe_outputs("main", key)
        assert result.ok, f"Query failed: {result.errors}"

        main_result = result.data['results']['main']
        value = main_result.get('value')

        if value is not None:
            print(f"  Has value: Yes")
            if 'shape' in main_result:
                shape = main_result['shape']
                print(f"  Shape: {shape}")
                if expected_shape:
                    assert shape == expected_shape, f"Expected shape {expected_shape}, got {shape}"
            print(f"  Description: {main_result.get('description')}")
            print(f"  ✓ Array property retrieved successfully")
        else:
            print(f"  Value: None (not available in this calculation)")


def test_tier2_xml_path_extraction():
    """Test Tier 2: Path-based extraction from parsed XML."""
    print("\n" + "="*60)
    print("TIER 2: XML Path Extraction Tests")
    print("="*60)

    # Test various XML paths
    test_paths = [
        ("qes:espresso.output.convergence_info.scf_conv.convergence_achieved", "Convergence status via path"),
        ("qes:espresso.output.band_structure.fermi_energy", "Fermi energy via path"),
        ("qes:espresso.output.basis_set.ecutwfc", "Wavefunction cutoff"),
        ("qes:espresso.output.symmetries.nsym", "Number of symmetries"),
        ("qes:espresso.input.control_variables.calculation", "Calculation type from input"),
        ("qes:espresso.input.control_variables.restart_mode", "Restart mode"),
        ("qes:espresso.output.algorithmic_info.real_space_q", "Real space q-point treatment"),
    ]

    for path, description in test_paths:
        print(f"\nTesting: {description}")
        print(f"  Path: {path}")

        result = query_qe_outputs("main", path)

        if not result.ok:
            # Field not found - this is expected for some paths
            print(f"  Not found: {result.errors[0]}")
            print(f"  (This path may not exist in this particular XML)")
            # Verify we get helpful suggestion
            assert "show_fields=True" in str(result.data.get('suggestion', '')), "Should suggest show_fields"
        else:
            main_result = result.data['results']['main']
            value = main_result.get('value')
            source = main_result.get('source')

            print(f"  Value: {value}")
            print(f"  Source: {source}")

            # Should be from XML path extraction
            assert source == 'xml_path', f"Expected source 'xml_path', got {source}"
            print(f"  ✓ Successfully extracted via XML path")

    # Test nested array access (if eigenvalues exist)
    print("\n\nTesting array indexing in paths:")

    # Try to get specific k-point data
    test_array_paths = [
        ("qes:espresso.output.band_structure.ks_energies.k_point.0", "First k-point data"),
        ("qes:espresso.output.atomic_structure.atomic_positions.atom.0", "First atom position"),
    ]

    for path, description in test_array_paths:
        print(f"\nTesting: {description}")
        print(f"  Path: {path}")

        result = query_qe_outputs("main", path)

        if not result.ok:
            print(f"  Not found: Path may not exist or array is empty")
            # Verify we get helpful suggestion
            assert "show_fields=True" in str(result.data.get('suggestion', '')), "Should suggest show_fields"
        else:
            main_result = result.data['results']['main']
            value = main_result.get('value')
            print(f"  Value type: {type(value).__name__}")
            if isinstance(value, dict):
                print(f"  Dict keys: {list(value.keys())[:5]}...")  # Show first 5 keys
            print(f"  ✓ Array indexing works")


def test_tier3_field_discovery():
    """Test Tier 3: Field discovery with show_fields."""
    print("\n" + "="*60)
    print("TIER 3: Field Discovery Tests")
    print("="*60)

    # Test explicit field discovery request
    print("\nTesting explicit show_fields=True:")

    result = query_qe_outputs("main", "any_key_here", show_fields=True)
    assert result.ok, f"Query failed: {result.errors}"

    # Now returns data directly, not in 'results' dict
    assert 'field_paths' in result.data, "Field paths not returned"
    assert 'total_fields' in result.data, "Total fields count not returned"
    assert 'usage' in result.data, "Usage instructions not returned"

    field_paths = result.data['field_paths']
    total_fields = result.data['total_fields']
    usage = result.data['usage']

    print(f"  Total fields found: {total_fields}")
    print(f"  Sample fields: {field_paths[:5]}")
    print(f"  Usage: {usage[:80]}...")

    # Verify field paths contain expected markers
    has_list_marker = any('[]' in path for path in field_paths)
    has_attr_marker = any('@' in path for path in field_paths)
    has_text_marker = any('#text' in path for path in field_paths)  # xmltodict uses #text for text content

    assert has_list_marker, "Should have list markers ([])"
    assert has_attr_marker, "Should have attribute markers (@)"
    assert has_text_marker, "Should have text content markers (#text)"

    print(f"  ✓ Field discovery returned successfully")

    # Test that show_fields=True works regardless of key
    print("\nTesting show_fields=True with different keys:")

    for key in ["total_energy", "nonexistent_key", "qes:espresso.fake.path"]:
        result = query_qe_outputs("main", key, show_fields=True)
        assert result.ok, f"Query failed for key '{key}': {result.errors}"

        assert 'field_paths' in result.data, f"Field paths not returned for key '{key}'"
        assert 'value' not in result.data, f"Should not extract value when show_fields=True"

        print(f"  Key '{key}': ✓ Returns field paths")


def test_batch_queries():
    """Test batch queries with multiple task IDs."""
    print("\n" + "="*60)
    print("BATCH QUERY TESTS")
    print("="*60)

    # Create another task for testing
    workspace = Path(os.environ['AGENT_WORKSPACE'])

    # Copy MoS2 data to create a "relax" task in a subdirectory
    # Must use subdirectory structure for task name detection
    relax_dir = workspace / "relax"
    relax_dir.mkdir(exist_ok=True)
    relax_save_dir = relax_dir / "MoS2.save"
    relax_save_dir.mkdir(exist_ok=True)

    source_xml = workspace / "MoS2.save" / "data-file-schema.xml"
    dest_xml = relax_save_dir / "data-file-schema.xml"
    shutil.copy2(source_xml, dest_xml)

    # Re-collect to include new task
    print("\nCollecting both tasks...")
    result = collect_xml_outputs()
    assert result.ok, f"Collect failed: {result.errors}"
    print(f"  Collected: {result.data['summary']}")

    # Test batch query for multiple tasks
    print("\nTesting batch query for total_energy:")

    result = query_qe_outputs(["main", "relax"], "total_energy")
    assert result.ok, f"Batch query failed: {result.errors}"

    results = result.data['results']
    assert 'main' in results, "main not in results"
    assert 'relax' in results, "relax not in results"

    print(f"  main energy: {results['main'].get('value')} hartree")
    print(f"  relax energy: {results['relax'].get('value')} hartree")
    print(f"  ✓ Batch query successful")

    # Test with non-existent task (should fail fast)
    print("\nTesting batch with non-existent task:")

    result = query_qe_outputs(["main", "nonexistent"], "total_energy")
    assert not result.ok, "Should fail when any task doesn't exist"
    assert "nonexistent" in result.errors[0], "Error should mention the missing task"

    print(f"  Expected failure: {result.errors[0]}")
    print(f"  ✓ Fails fast for missing tasks (correct behavior)")


def test_error_cases():
    """Test error handling and edge cases."""
    print("\n" + "="*60)
    print("ERROR HANDLING TESTS")
    print("="*60)

    # Test non-existent property
    print("\nTesting non-existent property:")

    result = query_qe_outputs("main", "completely_fake_property")
    assert not result.ok, "Should fail for non-existent property"
    print(f"  Error: {result.errors[0]}")
    print(f"  Suggestion: {result.data.get('suggestion', '')}")
    assert "show_fields=True" in str(result.data.get('suggestion', '')), "Should suggest using show_fields"
    print(f"  ✓ Handles non-existent properties correctly")

    # Test invalid path syntax
    print("\nTesting malformed path:")

    result = query_qe_outputs("main", "qes:espresso..double..dots")
    assert not result.ok, "Should fail for malformed path"
    print(f"  Error: {result.errors[0]}")
    print(f"  ✓ Handles malformed paths gracefully")


def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("QUERY_QE_OUTPUTS COMPREHENSIVE TEST SUITE")
    print("="*60)

    try:
        # Setup workspace
        workspace = setup_test_workspace()

        # Initialize database by collecting outputs
        print("\n" + "="*60)
        print("INITIALIZING DATABASE")
        print("="*60)

        result = collect_xml_outputs()
        if not result.ok:
            print(f"ERROR: Failed to collect outputs: {result.errors}")
            return 1

        print(f"Database initialized: {result.data['database']}")
        print(f"Collected tasks: {result.data['summary']}")

        # Verify database exists
        store_path = Path(workspace) / ".store" / "qe_outputs.db"
        assert store_path.exists(), f"Database not created at {store_path}"
        print(f"Database file size: {store_path.stat().st_size} bytes")

        # Run all test suites
        test_tier1_database_lookup()
        test_tier2_xml_path_extraction()
        test_tier3_field_discovery()
        test_batch_queries()
        test_error_cases()

        print("\n" + "="*60)
        print("ALL TESTS PASSED SUCCESSFULLY!")
        print("="*60)

        return 0

    except AssertionError as e:
        print(f"\n\nTEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1

    except Exception as e:
        print(f"\n\nUNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1

    finally:
        # Cleanup
        if 'workspace' in locals():
            cleanup_workspace(workspace)


if __name__ == "__main__":
    exit(main())