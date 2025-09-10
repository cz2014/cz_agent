"""
Visualization tool with consistent styling.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.style as mplstyle
from pathlib import Path
from typing import Dict, List, Any, Optional, Union, Tuple

from .core import ResultEnvelope


# Default style configuration
DEFAULT_STYLE = {
    "figure_size": (10, 6),
    "dpi": 300,
    "font_size": 12,
    "line_width": 2.0,
    "marker_size": 6,
    "colors": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"],
    "grid": True,
    "grid_alpha": 0.3,
    "spine_width": 1.0,
    "tight_layout": True,
}


class StyleManager:
    """Manage consistent plot styling."""
    
    def __init__(self, style_profile: Optional[Dict[str, Any]] = None):
        self.style = DEFAULT_STYLE.copy()
        if style_profile:
            self.style.update(style_profile)
        
        # Set matplotlib defaults
        plt.rcParams.update({
            'font.size': self.style['font_size'],
            'figure.figsize': self.style['figure_size'],
            'figure.dpi': self.style['dpi'],
            'lines.linewidth': self.style['line_width'],
            'lines.markersize': self.style['marker_size'],
            'grid.alpha': self.style['grid_alpha'],
        })
    
    def apply_style(self, ax):
        """Apply consistent styling to matplotlib axis."""
        if self.style['grid']:
            ax.grid(True, alpha=self.style['grid_alpha'])
        
        for spine in ax.spines.values():
            spine.set_linewidth(self.style['spine_width'])


class PlotGenerator:
    """Generate different types of plots."""
    
    def __init__(self, style_manager: StyleManager):
        self.style = style_manager
    
    def energy_vs_shift(
        self,
        data: Dict[str, Any],
        save_path: str,
        title: Optional[str] = None
    ) -> Dict[str, Any]:
        """Plot energy vs shift/offset for sliding calculations."""
        fig, ax = plt.subplots()
        
        shifts = data.get("shifts", [])
        energies = data.get("energies", [])
        
        if not shifts or not energies:
            raise ValueError("Missing shifts or energies data")
        
        # Plot energy curve
        ax.plot(shifts, energies, 'o-', 
                color=self.style.style['colors'][0],
                linewidth=self.style.style['line_width'],
                markersize=self.style.style['marker_size'])
        
        # Find minimum
        if energies:
            min_idx = np.argmin(energies)
            min_shift = shifts[min_idx]
            min_energy = energies[min_idx]
            
            ax.axvline(min_shift, color='red', linestyle='--', alpha=0.7, label=f'Min at {min_shift:.3f}')
            ax.plot(min_shift, min_energy, 'ro', markersize=8, label=f'ΔE = {min_energy:.3f} eV')
        
        ax.set_xlabel('Shift Parameter')
        ax.set_ylabel('Energy (eV)')
        ax.set_title(title or 'Energy vs Shift')
        ax.legend()
        
        self.style.apply_style(ax)
        
        if self.style.style['tight_layout']:
            plt.tight_layout()
        
        plt.savefig(save_path, dpi=self.style.style['dpi'], bbox_inches='tight')
        plt.close(fig)
        
        return {
            "min_shift": min_shift if energies else None,
            "min_energy": min_energy if energies else None,
            "data_points": len(energies)
        }
    
    def convergence_plot(
        self,
        data: Dict[str, Any],
        save_path: str,
        title: Optional[str] = None
    ) -> Dict[str, Any]:
        """Plot convergence curves (energy vs iteration, etc.)."""
        fig, ax = plt.subplots()
        
        x_data = data.get("x", [])
        y_data = data.get("y", [])
        x_label = data.get("x_label", "Iteration")
        y_label = data.get("y_label", "Energy")
        
        if not x_data or not y_data:
            raise ValueError("Missing x or y data")
        
        ax.plot(x_data, y_data, 'o-', 
                color=self.style.style['colors'][1],
                linewidth=self.style.style['line_width'],
                markersize=self.style.style['marker_size'])
        
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(title or f'{y_label} Convergence')
        
        self.style.apply_style(ax)
        
        if self.style.style['tight_layout']:
            plt.tight_layout()
        
        plt.savefig(save_path, dpi=self.style.style['dpi'], bbox_inches='tight')
        plt.close(fig)
        
        return {
            "final_value": y_data[-1] if y_data else None,
            "data_points": len(y_data)
        }
    
    def line_plot(
        self,
        data: Dict[str, Any],
        save_path: str,
        title: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generic line plot."""
        fig, ax = plt.subplots()
        
        series = data.get("series", [])
        if not series:
            raise ValueError("No series data provided")
        
        for i, series_data in enumerate(series):
            x = series_data.get("x", [])
            y = series_data.get("y", [])
            label = series_data.get("label", f"Series {i+1}")
            
            color = self.style.style['colors'][i % len(self.style.style['colors'])]
            ax.plot(x, y, 'o-', color=color, label=label,
                    linewidth=self.style.style['line_width'],
                    markersize=self.style.style['marker_size'])
        
        x_label = data.get("x_label", "X")
        y_label = data.get("y_label", "Y")
        
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(title or "Line Plot")
        
        if len(series) > 1:
            ax.legend()
        
        self.style.apply_style(ax)
        
        if self.style.style['tight_layout']:
            plt.tight_layout()
        
        plt.savefig(save_path, dpi=self.style.style['dpi'], bbox_inches='tight')
        plt.close(fig)
        
        return {
            "series_count": len(series),
            "total_points": sum(len(s.get("y", [])) for s in series)
        }
    
    def scatter_plot(
        self,
        data: Dict[str, Any],
        save_path: str,
        title: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generic scatter plot."""
        fig, ax = plt.subplots()
        
        x = data.get("x", [])
        y = data.get("y", [])
        
        if not x or not y:
            raise ValueError("Missing x or y data")
        
        colors = data.get("colors", None)
        if colors:
            scatter = ax.scatter(x, y, c=colors, s=self.style.style['marker_size']**2, alpha=0.7)
            plt.colorbar(scatter, ax=ax)
        else:
            ax.scatter(x, y, color=self.style.style['colors'][0], 
                      s=self.style.style['marker_size']**2, alpha=0.7)
        
        x_label = data.get("x_label", "X")
        y_label = data.get("y_label", "Y")
        
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(title or "Scatter Plot")
        
        self.style.apply_style(ax)
        
        if self.style.style['tight_layout']:
            plt.tight_layout()
        
        plt.savefig(save_path, dpi=self.style.style['dpi'], bbox_inches='tight')
        plt.close(fig)
        
        return {
            "data_points": len(x)
        }


def plot(
    series: Union[Dict, List[Dict], str],
    kind: str,
    style_profile: Optional[Union[Dict[str, Any], str]] = None,
    save_path: str = "figure.png",
    title: Optional[str] = None,
    **kwargs
) -> ResultEnvelope:
    """
    Create plots with consistent styling.
    
    Args:
        series: Data series (dict or list of dicts)
        kind: Plot type ('energy-vs-shift', 'convergence', 'line', 'scatter')
        style_profile: Custom style overrides
        save_path: Path to save the figure
        title: Plot title
        **kwargs: Additional plot parameters
    
    Returns:
        ResultEnvelope with plot information
    """
    try:
        # Add workspace validation for save_path
        from .core import validate_workspace_path, ensure_dict
        valid, error = validate_workspace_path(save_path, "save_path")
        if not valid:
            return ResultEnvelope(
                ok=False,
                errors=[error or "Save path validation failed"],
                provenance={"tool": "viz.plot", "version": "1.0"}
            )
        
        # Handle string representations of dict parameters
        try:
            # Handle series - could be Dict, List[Dict], or string representation
            if isinstance(series, str):
                import ast
                series = ast.literal_eval(series)
            elif isinstance(series, list):
                # Check if any list items are strings and convert them
                series = [ensure_dict(item, f"series[{i}]") if isinstance(item, str) else item 
                          for i, item in enumerate(series)]
            else:
                series = ensure_dict(series, "series")
            
            # Handle style_profile
            style_profile = ensure_dict(style_profile, "style_profile") if style_profile else None
        except (ValueError, SyntaxError) as e:
            return ResultEnvelope(
                ok=False,
                errors=[f"Failed to parse dictionary parameters: {str(e)}"],
                provenance={"tool": "viz.plot", "version": "1.0"}
            )
        
        # Ensure save directory exists
        save_path_obj = Path(save_path)
        save_path_obj.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize style manager and plot generator
        style_manager = StyleManager(style_profile)
        plotter = PlotGenerator(style_manager)
        
        # Convert single series to list format if needed
        if isinstance(series, dict) and "series" not in series and kind == "line":
            series = {"series": [series]}
        
        # Generate plot based on kind
        if kind == "energy-vs-shift":
            plotter.energy_vs_shift(series, save_path, title)
        elif kind == "convergence":
            plotter.convergence_plot(series, save_path, title)
        elif kind == "line":
            plotter.line_plot(series, save_path, title)
        elif kind == "scatter":
            plotter.scatter_plot(series, save_path, title)
        else:
            raise ValueError(f"Unknown plot kind: {kind}")
        
        # Generate summary based on plot kind
        kind_map = {
            "energy-vs-shift": "energy vs shift",
            "convergence": "convergence",
            "line": "line",
            "scatter": "scatter"
        }
        plot_type = kind_map.get(kind, kind)
        
        return ResultEnvelope(
            ok=True,
            data={
                "file_path": save_path,
                "file_type": "plot",
                "plot_kind": kind,
                "summary": f"Saved {plot_type} plot"
            },
            provenance={"tool": "viz.plot", "version": "1.0"}
        )
        
    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"Plot generation failed: {str(e)}"],
            provenance={"tool": "viz.plot", "version": "1.0"}
        )