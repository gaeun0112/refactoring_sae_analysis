"""Visualization module for scatter plots and analysis results."""

import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Any, Optional, Tuple, Union
from pathlib import Path

from src.utils.file_utils import load_json, save_json

logger = logging.getLogger(__name__)


class SAEVisualizer:
    """Creates visualizations for SAE analysis results."""

    def __init__(
        self,
        color_scheme: Optional[Dict[str, str]] = None,
        figure_size: Tuple[int, int] = (10, 8),
        dpi: int = 300
    ):
        """
        Initialize visualizer.

        Args:
            color_scheme: Color mapping for different categories
            figure_size: Default figure size
            dpi: Figure DPI
        """
        self.color_scheme = color_scheme or {
            'known': '#82B366',
            'unknown': '#FF9999',
            'background': 'grey'
        }
        self.figure_size = figure_size
        self.dpi = dpi

        logger.info("SAEVisualizer initialized")

    def create_scatter_plot(
        self,
        feature_data: Dict[str, List[Dict[str, Any]]],
        entity_type: str,
        output_path: Optional[Union[str, Path]] = None,
        top_k: int = 10,
        show_labels: bool = True,
        title: Optional[str] = None
    ) -> plt.Figure:
        """
        Create scatter plot of SAE feature activation frequencies.

        Args:
            feature_data: Dictionary with 'known' and 'unknown' feature lists
            entity_type: Entity type name for title
            output_path: Path to save plot
            top_k: Number of top features to highlight
            show_labels: Whether to show feature labels
            title: Custom title for plot

        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figure_size, dpi=self.dpi)

        if title is None:
            title = f'SAE Feature Activation Frequencies: {entity_type.capitalize()}'

        # Plot background points (all features)
        for label in ['known', 'unknown']:
            if label not in feature_data:
                continue

            features = feature_data[label]
            if not features:
                continue

            # Extract coordinates for all features
            x_all = [f['freq_acts_known'] * 100 for f in features]
            y_all = [f['freq_acts_unknown'] * 100 for f in features]

            # Plot all features as background
            ax.scatter(x_all, y_all, color='grey', alpha=0.02, s=20)

            # Highlight top k features
            top_features = features[:top_k]
            x_top = [f['freq_acts_known'] * 100 for f in top_features]
            y_top = [f['freq_acts_unknown'] * 100 for f in top_features]

            ax.scatter(
                x_top, y_top,
                color=self.color_scheme[label],
                alpha=0.6,
                s=50,
                label=label.capitalize()
            )

            # Add labels if requested
            if show_labels:
                for f in top_features:
                    ax.annotate(
                        f"L{f['layer']}F{f['latent_idx']}",
                        (f['freq_acts_known'] * 100, f['freq_acts_unknown'] * 100),
                        xytext=(5, 5),
                        textcoords='offset points',
                        fontsize=8,
                        alpha=0.7
                    )

        # Add diagonal reference line
        ax.plot([0, 105], [0, 105], color='grey', linestyle='--', alpha=0.25)

        # Formatting
        ax.set_xlim(0, 105)
        ax.set_ylim(0, 105)
        ax.set_xlabel('Activation Frequency Known Entities (%)', fontsize=12)
        ax.set_ylabel('Activation Frequency Unknown Entities (%)', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save if path provided
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Scatter plot saved to: {output_path}")

        return fig

    def create_interactive_scatter_plot(
        self,
        feature_data: Dict[str, List[Dict[str, Any]]],
        entity_type: str,
        output_path: Optional[Union[str, Path]] = None,
        top_k: int = 10,
        title: Optional[str] = None
    ) -> go.Figure:
        """
        Create interactive scatter plot using Plotly.

        Args:
            feature_data: Dictionary with 'known' and 'unknown' feature lists
            entity_type: Entity type name
            output_path: Path to save plot
            top_k: Number of top features to highlight
            title: Custom title

        Returns:
            Plotly figure
        """
        if title is None:
            title = f'SAE Feature Activation Frequencies: {entity_type.capitalize()}'

        fig = go.Figure()

        for label in ['known', 'unknown']:
            if label not in feature_data:
                continue

            features = feature_data[label]
            if not features:
                continue

            # Background points
            x_all = [f['freq_acts_known'] * 100 for f in features]
            y_all = [f['freq_acts_unknown'] * 100 for f in features]

            fig.add_trace(go.Scatter(
                x=x_all,
                y=y_all,
                mode='markers',
                marker=dict(color='grey', opacity=0.02, size=4),
                showlegend=False,
                hoverinfo='skip'
            ))

            # Top features
            top_features = features[:top_k]
            x_top = [f['freq_acts_known'] * 100 for f in top_features]
            y_top = [f['freq_acts_unknown'] * 100 for f in top_features]
            hover_text = [
                f"L{f['layer']}F{f['latent_idx']}<br>"
                f"Score: {f['score']:.3f}<br>"
                f"Known: {f['freq_acts_known']:.1%}<br>"
                f"Unknown: {f['freq_acts_unknown']:.1%}"
                for f in top_features
            ]

            fig.add_trace(go.Scatter(
                x=x_top,
                y=y_top,
                mode='markers',
                marker=dict(
                    color=self.color_scheme[label],
                    opacity=0.6,
                    size=8
                ),
                name=label.capitalize(),
                text=hover_text,
                hovertemplate='%{text}<extra></extra>'
            ))

        # Add diagonal line
        fig.add_shape(
            type="line",
            x0=0, y0=0, x1=105, y1=105,
            line=dict(color="grey", width=2, dash="dash"),
            opacity=0.25
        )

        # Layout
        fig.update_layout(
            title=title,
            xaxis_title='Activation Frequency Known Entities (%)',
            yaxis_title='Activation Frequency Unknown Entities (%)',
            xaxis=dict(range=[0, 105]),
            yaxis=dict(range=[0, 105]),
            width=800,
            height=600,
            template='plotly_white'
        )

        # Save if path provided
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.write_html(str(output_path.with_suffix('.html')))
            fig.write_image(str(output_path.with_suffix('.png')))
            logger.info(f"Interactive plot saved to: {output_path}")

        return fig

    def create_layerwise_plot(
        self,
        layerwise_data: Dict[str, Dict[int, List[float]]],
        entity_types: List[str],
        known_label: str = 'known',
        output_path: Optional[Union[str, Path]] = None,
        title: Optional[str] = None
    ) -> go.Figure:
        """
        Create layerwise evolution plot.

        Args:
            layerwise_data: Data organized by entity_type -> layer -> scores
            entity_types: List of entity types
            known_label: Label for known/unknown
            output_path: Path to save plot
            title: Custom title

        Returns:
            Plotly figure
        """
        if title is None:
            title = f'Layerwise SAE Feature Scores: {known_label.capitalize()}'

        fig = go.Figure()

        colors = ['#6C8EBF', '#303030', '#82B366', '#8C564B']

        for i, entity_type in enumerate(entity_types):
            if entity_type not in layerwise_data:
                continue

            layers = sorted(layerwise_data[entity_type].keys())
            scores = [layerwise_data[entity_type][layer] for layer in layers]

            # Calculate statistics
            means = [np.mean(score_list) for score_list in scores]
            mins = [np.min(score_list) for score_list in scores]
            maxs = [np.max(score_list) for score_list in scores]

            error_y_upper = [max_val - mean_val for max_val, mean_val in zip(maxs, means)]
            error_y_lower = [mean_val - min_val for mean_val, min_val in zip(mins, means)]

            fig.add_trace(go.Scatter(
                x=layers,
                y=means,
                error_y=dict(
                    type='data',
                    array=error_y_upper,
                    arrayminus=error_y_lower,
                    visible=True
                ),
                mode='lines+markers',
                name=entity_type.capitalize(),
                line=dict(color=colors[i % len(colors)]),
                opacity=0.6
            ))

        # Layout
        fig.update_layout(
            title=title,
            xaxis_title='Layer',
            yaxis_title='Score',
            template='plotly_white',
            width=800,
            height=500
        )

        # Save if path provided
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.write_html(str(output_path.with_suffix('.html')))
            fig.write_image(str(output_path.with_suffix('.png')))
            logger.info(f"Layerwise plot saved to: {output_path}")

        return fig

    def create_summary_dashboard(
        self,
        results_data: Dict[str, Any],
        output_path: Union[str, Path],
        entity_types: List[str]
    ):
        """
        Create summary dashboard with multiple plots.

        Args:
            results_data: Complete analysis results
            output_path: Directory to save plots
            entity_types: List of entity types to include
        """
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Creating summary dashboard in: {output_path}")

        # Create scatter plots for each entity type
        for entity_type in entity_types:
            if entity_type in results_data:
                # Static scatter plot
                static_path = output_path / f"scatter_{entity_type}.png"
                self.create_scatter_plot(
                    results_data[entity_type],
                    entity_type,
                    static_path
                )

                # Interactive scatter plot
                interactive_path = output_path / f"scatter_{entity_type}_interactive"
                self.create_interactive_scatter_plot(
                    results_data[entity_type],
                    entity_type,
                    interactive_path
                )

        # Create combined overview
        self._create_overview_plot(results_data, output_path, entity_types)

        logger.info("Dashboard creation complete")

    def _create_overview_plot(
        self,
        results_data: Dict[str, Any],
        output_path: Path,
        entity_types: List[str]
    ):
        """Create overview plot with summary statistics."""
        # Calculate summary statistics
        summary_stats = {}

        for entity_type in entity_types:
            if entity_type not in results_data:
                continue

            stats = {'known': {}, 'unknown': {}}

            for label in ['known', 'unknown']:
                if label in results_data[entity_type]:
                    features = results_data[entity_type][label]
                    if features:
                        scores = [f['score'] for f in features[:10]]  # Top 10
                        stats[label] = {
                            'mean_score': np.mean(scores),
                            'max_score': np.max(scores),
                            'count': len(features)
                        }

            summary_stats[entity_type] = stats

        # Create bar plot of mean scores
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # Mean scores comparison
        entity_names = list(summary_stats.keys())
        known_scores = [summary_stats[et]['known'].get('mean_score', 0) for et in entity_names]
        unknown_scores = [summary_stats[et]['unknown'].get('mean_score', 0) for et in entity_names]

        x = np.arange(len(entity_names))
        width = 0.35

        ax1.bar(x - width/2, known_scores, width, label='Known', color=self.color_scheme['known'])
        ax1.bar(x + width/2, unknown_scores, width, label='Unknown', color=self.color_scheme['unknown'])

        ax1.set_xlabel('Entity Type')
        ax1.set_ylabel('Mean Separation Score')
        ax1.set_title('Mean SAE Feature Separation Scores')
        ax1.set_xticks(x)
        ax1.set_xticklabels([et.capitalize() for et in entity_names])
        ax1.legend()

        # Feature counts
        known_counts = [summary_stats[et]['known'].get('count', 0) for et in entity_names]
        unknown_counts = [summary_stats[et]['unknown'].get('count', 0) for et in entity_names]

        ax2.bar(x - width/2, known_counts, width, label='Known', color=self.color_scheme['known'])
        ax2.bar(x + width/2, unknown_counts, width, label='Unknown', color=self.color_scheme['unknown'])

        ax2.set_xlabel('Entity Type')
        ax2.set_ylabel('Number of Features')
        ax2.set_title('Number of SAE Features Found')
        ax2.set_xticks(x)
        ax2.set_xticklabels([et.capitalize() for et in entity_names])
        ax2.legend()

        plt.tight_layout()
        plt.savefig(output_path / 'overview_summary.png', dpi=self.dpi, bbox_inches='tight')
        plt.close()


def create_visualizer(**kwargs) -> SAEVisualizer:
    """
    Create and return an SAEVisualizer instance.

    Args:
        **kwargs: Arguments for SAEVisualizer

    Returns:
        Configured SAEVisualizer instance
    """
    return SAEVisualizer(**kwargs)