# A. Add structure reading and writing capability to LLM
1. Enable structure from file reading. Add a mcp functoin in @mcp_tools/qe.py, this function will be open to prepare phase. This function will use ase or pymatgen to return the structures (including atom element, cell, atom positions) in a format machine can read.
2. Enable strcutre download from internect, follow the .vaspilot/src/vaspilot/, use materials project api to download the structure. 
3. Revise the plan prompt, let the LLM determine the where to obtain the material structure. Also make the LLM return structured output with an additional vairable 'structure_from', this variable can be 'materials_project', 'from_file' or 'fallback'. This should be added into the plan.
4. Revise the QEInputGenerator class in @mcp_tools/qe.py, remove the fallback structure or pp_mapping. Try to make the structure in pydentic type (or anything other type). Also, revise the make_input, especially the variable 'structure' input, make it identical to the structure type of QEInputGenerator. Think harder on how to design a better framework to obtain, generate or pass the structures. 

# B. Add pseudopotential finding and mapping capability to LLM
The pseudopotential (PP) filename should be correctly passed to the qe input generation function. This should be achieved by the a PP mapping dict stored in the agentstate. 

## General user interaction logic
From user's end, the user can tell the LLM which is the PP directory. For example, the user will tell LLM "the pseudopotential directory is ./" in plan phase. Then the LLM will use the mcp function to read all filenames under this directory, then generate a PP mapping dict and store it in the agentstate. From the LLM's end, the plan prompt (or the docstring of the mcp functoins) should contain "only if the user specifically tell the pseudopotential directory, the LLM will use this mcp tool to create the PP mapping dict, otherwise let the PP dict to be empty". So if the user didn't specify the PP directory, the PP dict is empty, and when creating qe input files, use the default scheme: element.upf. 

## Implementations:
1. Implement a new mcp tool function, this function will return the PP mapping dict. This can be hardcoded. QE only support .UPF (or .upf) files. So this can be relatively easy. The PP filename includes "Mo.upf" or "Mo.UPF" or "Mo_ONCV_PBE-1.2.upf". And mcp tool function will return a dict including {'Mo': 'Mo.upf', .....}.
2. Good docstring for this mcp tool function, let the LLM to call this mcp tool function only when user especially mentioned.
3. Use this PP mapping dict when creating qe input, and also make good fallback method.
4. Add a default PP directory in llm_config.yaml, this directory will be used when using the fallback method.   

## Revision:

### Goal
The PP mapping and finding require some revision, current scheme is not flexible enough. For example, the user might want to use multiple pp to compare the energy difference. This requires multiple PP mapping dict. 

### Implmentations:
1. Move this mcp functoin (currently 'scan_pseudopotentials') to prepare phase
2. Save the pp_path list (list of path to PP) in the agenstate in the plan phase. This pp_path list should be a pydentic type including two thing, the path to PP, and a crisp description for this PP (for example, 'soc', 'pbe' etc.). This pp_path list should be in WorkflowPlan, and remove the pp_map in the WorkflowPlan. So do not save the pp_map, the return of scan_pseudopotential should be only in the message and the LLM can access this from local message in prepare phase.  

## Example for Mo PP
- Mo.pz-nc-sr-04_psl.0.1.UPF
- Mo.pbe-spn-rrkjus_psl.1.0.0.UPF
- Mo.pbesol-spn-paw.UPF
- Mo.rel-pbe-nc.UPF
- Mo_ONCV_PBE-1.2.UPF
- Mo.UPF
- Mo.upf
