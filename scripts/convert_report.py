import markdown
import os

def convert_report_to_html():
    md_file = "FINAL_PROJECT_REPORT.md"
    html_file = "FINAL_PROJECT_REPORT.html"
    
    if not os.path.exists(md_file):
        print(f"Error: {md_file} not found.")
        return

    with open(md_file, "r", encoding="utf-8") as f:
        text = f.read()

    # Convert to HTML
    html_body = markdown.markdown(text, extensions=['tables', 'fenced_code'])
    
    # Modern CSS for a professional report
    css = """
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; line-height: 1.6; max-width: 900px; margin: 0 auto; padding: 40px; color: #333; }
        h1 { color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }
        h2 { color: #2c3e50; margin-top: 30px; }
        h3 { color: #34495e; }
        table { border-collapse: collapse; width: 100%; margin: 20px 0; }
        th, td { border: 1px solid #ddd; padding: 12px; text-align: left; }
        th { background-color: #f2f2f2; color: #2c3e50; }
        tr:nth-child(even) { background-color: #f9f9f9; }
        img { max-width: 100%; height: auto; border: 1px solid #ddd; box-shadow: 2px 2px 10px rgba(0,0,0,0.1); margin: 20px 0; }
        code { background-color: #f8f9fa; padding: 2px 5px; border-radius: 3px; font-family: 'Consolas', monospace; }
        blockquote { border-left: 5px solid #3498db; margin: 20px 0; padding: 10px 20px; background-color: #ecf0f1; }
        @media print {
            body { padding: 0; max-width: 100%; }
            a { text-decoration: none; color: #333; }
        }
    </style>
    """
    
    # Add charts if they exist
    charts_section = ""
    if os.path.exists("results/plots/model_comparison.png"):
        charts_section += "<h2>Visualizations</h2>"
        charts_section += "<h3>Global Model Comparison</h3>"
        charts_section += '<img src="results/plots/model_comparison.png" alt="Model Comparison">'
        
    if os.path.exists("results/plots/per_label_comparison.png"):
        charts_section += "<h3>Per-Label Performance</h3>"
        charts_section += '<img src="results/plots/per_label_comparison.png" alt="Per-Label Comparison">'

    # Full HTML structure
    full_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Project Report</title>
        {css}
    </head>
    <body>
        {html_body}
        {charts_section}
    </body>
    </html>
    """
    
    with open(html_file, "w", encoding="utf-8") as f:
        f.write(full_html)
        
    print(f"Successfully converted report to {html_file}")
    print("OPEN this file in your browser and press Ctrl+P -> Save as PDF.")

if __name__ == "__main__":
    convert_report_to_html()
