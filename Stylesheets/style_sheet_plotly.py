# Define the custom Plotly theme as a Python dictionary
custom_theme = {
    "layout": {
        # Set the width and height of the plot
        "width": 1000,
        "height": 500,
        # Enable automatic resizing of the plot
        "autosize": True,
        # Set the default font size for the plot
        "font": {"size": 16},
        # Configure the title: font size, centering over the plot area
        "title": {
            # Set the title font size
            "font": {"size": 24},
            # Center title over plot area
            "x": 0.5,
            "xanchor": "center",
            "yanchor": "top",
        },
        # Configure the legend settings
        "legend": {
            # Set the font size for the legend
            "font": {"size": 16},
            # Anchor the legend to the left
            "xanchor": "left",
            # Position the legend slightly outside the plot
            "x": 1.05,
            "y": 1,
            # Set the font size for the legend title
            "title": {"font": {"size": 24}},
        },
        # Configure the x-axis settings
        "xaxis": {
            # Set the font size for the x-axis title and add space
            "title": {"font": {"size": 16}, "standoff": 20},
            # Set the font size for the x-axis tick labels
            "tickfont": {"size": 16},
            # Disable the grid lines on the x-axis
            "showgrid": False,
            # Enable and style the x-axis line
            "showline": True,
            # Set the x-axis line color
            "linecolor": "black",
            # Set the x-axis line width
            "linewidth": 1,
            # Automatically adjust margins for the x-axis
            "automargin": True,
            # Disable the zero line on the x-axis
            "zeroline": False,
        },
        # Configure the y-axis settings
        "yaxis": {
            # Set the font size for the y-axis title and add space
            "title": {"font": {"size": 16}, "standoff": 20},
            # Set the font size for the y-axis tick labels
            "tickfont": {"size": 16},
            # Disable the grid lines on the y-axis
            "showgrid": False,
            # Enable and style the y-axis line
            "showline": True,
            # Set the y-axis line color
            "linecolor": "black",
            # Set the y-axis line width
            "linewidth": 1,
            # Automatically adjust margins for the y-axis
            "automargin": True,
            # Disable the zero line on the y-axis
            "zeroline": False,
        },
        # Set the background color for the plot area
        "plot_bgcolor": "white",
        # Set the background color for the entire figure
        "paper_bgcolor": "white",
        # Enable hover mode to show information closest to the cursor
        "hovermode": "closest",
        # Set the margins around the plot
        "margin": {"l": 60, "r": 50, "t": 70, "b": 70},
        # Define the default color palette for the plot
        "colorway": ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A"],
    }
}
