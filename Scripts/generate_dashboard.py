import os

def create_integrated_dashboard():
    print("Generating Integrated Hackathon Dashboard...")
    
    # Paths (Relative to the HTML file in root)
    img_dir = "Outputs/Images"
    
    # Load Summary Table Data
    table_rows = ""
    try:
        if os.path.exists('summary_table_data.txt'):
            with open('summary_table_data.txt', 'r') as f:
                for line in f:
                    parts = line.strip().split('|')
                    if len(parts) == 7:
                        mod, vacc, aacc, dacc, vf1, af1, df1 = parts
                        table_rows += f"""
                        <tr>
                            <td style='text-align:left;'>{mod}</td>
                            <td class='val'>{"<b>"+vacc+"</b>" if mod=="Fusion (EEG & ECG)" else vacc}</td>
                            <td class='val'>{aacc}</td>
                            <td class='val'>{dacc}</td>
                            <td class='val'>{vf1}</td>
                            <td class='val'>{af1}</td>
                            <td class='val'>{df1}</td>
                        </tr>
                        """
    except Exception as e:
        print(f"Error reading summary table: {e}")

    # Benchmark Results from the DREAMER Paper
    paper_rows = """
    <tr class='sep-row'><td colspan='7'><b>Benchmark Results (DREAMER Original Paper)</b></td></tr>
    <tr><td style='text-align:left;'>EEG (Paper)</td><td class='val'>0.6249</td><td class='val'>0.6217</td><td class='val'>0.6184</td><td class='val'>0.5184</td><td class='val'>0.5767</td><td class='val'>0.6166</td></tr>
    <tr><td style='text-align:left;'>ECG (Paper)</td><td class='val'>0.6237</td><td class='val'>0.6237</td><td class='val'>0.6157</td><td class='val'>0.5305</td><td class='val'>0.5798</td><td class='val'>0.6145</td></tr>
    <tr><td style='text-align:left;'>Fusion (Paper)</td><td class='val'>0.6184</td><td class='val'>0.6232</td><td class='val'>0.6184</td><td class='val'>0.5213</td><td class='val'>0.5750</td><td class='val'>0.6171</td></tr>
    <tr class='sep-row'><td colspan='7'><b>Other Datasets Comparison</b></td></tr>
    <tr><td style='text-align:left;'>DEAP EEG</td><td class='val'>0.5760</td><td class='val'>0.6200</td><td class='val'>N/A</td><td class='val'>0.5630</td><td class='val'>0.5830</td><td class='val'>N/A</td></tr>
    <tr><td style='text-align:left;'>MAHNOB-HCI</td><td class='val'>0.5700</td><td class='val'>0.5240</td><td class='val'>N/A</td><td class='val'>0.5600</td><td class='val'>0.4200</td><td class='val'>N/A</td></tr>
    """

    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>EEG Emotion Recognition - Submission Dashboard</title>
        <style>
            body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; line-height: 1.6; color: #333; max-width: 1200px; margin: 0 auto; padding: 20px; background-color: #f4f7f6; }}
            .header {{ background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); color: white; padding: 40px; border-radius: 10px; text-align: center; margin-bottom: 30px; box-shadow: 0 4px 15px rgba(0,0,0,0.1); }}
            .section {{ background: white; padding: 25px; border-radius: 10px; margin-bottom: 30px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); border-left: 5px solid #2a5298; }}
            h2 {{ color: #1e3c72; border-bottom: 2px solid #eee; padding-bottom: 10px; }}
            .grid {{ display: flex; flex-wrap: wrap; gap: 20px; justify-content: space-around; }}
            .card {{ flex: 1; min-width: 45%; background: #fff; padding: 15px; border: 1px solid #eee; border-radius: 8px; text-align: center; }}
            .card img {{ max-width: 100%; border-radius: 5px; }}
            
            .results-table {{ width: 100%; border-collapse: collapse; margin-top: 20px; font-family: "Times New Roman", Times, serif; }}
            .results-table th, .results-table td {{ border-top: 1px solid #000; border-bottom: 1px solid #000; padding: 10px; text-align: center; font-size: 0.95em; }}
            .results-table th {{ background-color: #f9f9f9; font-weight: bold; }}
            .results-table .top-header {{ border-top: 3px solid #000; }}
            .results-table .sub-header {{ border-bottom: 2px solid #000; }}
            .results-table .sep-row td {{ background-color: #eef2f7; text-align: left; font-weight: bold; border-bottom: 1px solid #ccc; font-family: 'Segoe UI', sans-serif; }}
            .val {{ font-family: 'Courier New', Courier, monospace; }}
            
            .badge {{ display: inline-block; padding: 5px 12px; border-radius: 20px; background: #2a5298; color: white; font-size: 0.8em; margin-bottom: 10px; }}
            .footer {{ text-align: center; padding: 30px; color: #999; font-size: 0.9em; }}
        </style>
    </head>
    <body>

    <div class="header">
        <h1>EEG Emotion Recognition Pipeline</h1>
        <p>Scientific Result Dashboard & Comparative Analysis</p>
    </div>

    <!-- COMPARISON TABLE SECTION -->
    <div class="section">
        <span class="badge">Performance Summary</span>
        <h2>Comparative Classification Results</h2>
        <p>Comparison of our results (5-Fold Cross-Validation) against the original DREAMER paper benchmarks.</p>
        
        <table class="results-table">
            <thead>
                <tr class="top-header">
                    <th rowspan="2">Modality</th>
                    <th colspan="3">Accuracy</th>
                    <th colspan="3">F1 Score</th>
                </tr>
                <tr class="sub-header">
                    <th>Valence</th>
                    <th>Arousal</th>
                    <th>Dominance</th>
                    <th>Valence</th>
                    <th>Arousal</th>
                    <th>Dominance</th>
                </tr>
            </thead>
            <tbody>
                <tr class='sep-row'><td colspan='7'><b>Our Implementation (Validated Results)</b></td></tr>
                {table_rows}
                {paper_rows}
            </tbody>
        </table>
        <p style="font-size: 0.9em; color: #666; margin-top: 15px;">
            <i>*Note: Our results are obtained using Stratified 5-Fold Cross-Validation to ensure scientific integrity and prevent overfitting.</i>
        </p>
    </div>

    <!-- VISUALIZATIONS -->
    <div class="section">
        <span class="badge">Phase 1</span>
        <h2>Emotional Space Visualization</h2>
        <div class="grid">
            <div class="card">
                <img src="{img_dir}/arousal_valence_plot.png" alt="Circumplex Model">
                <p><strong>Circumplex Model Distribution</strong></p>
            </div>
            <div class="card">
                <img src="{img_dir}/vad_correlation.png" alt="Correlation Heatmap">
                <p><strong>VAD Correlation Heatmap</strong></p>
            </div>
        </div>
    </div>

    <div class="section">
        <span class="badge">Phase 2</span>
        <h2>Signal Integrity & Cleaning</h2>
        <div class="grid">
            <div class="card">
                <img src="{img_dir}/psd_filtering_proof.png" alt="Filtering Proof">
                <p><strong>Filtering Spectrum</strong></p>
            </div>
            <div class="card">
                <img src="{img_dir}/asr_cleaning_proof.png" alt="ASR Cleaning">
                <p><strong>ASR Signal Repair</strong></p>
            </div>
        </div>
    </div>

    <div class="section">
        <span class="badge">Phase 5 - Bonus</span>
        <h2>Brain Topography Maps</h2>
        <div class="grid">
            <div class="card">
                <img src="{img_dir}/brain_topography_maps.png" alt="Topomaps">
                <p><strong>Frequency Band Power Scalp Maps</strong></p>
            </div>
            <div class="card">
                <img src="{img_dir}/alpha_valence_topography.png" alt="Alpha Asymmetry">
                <p><strong>Frontal Alpha Lateralization</strong></p>
            </div>
        </div>
    </div>

    <div class="footer">
        <p>EEG Emotion Classification | Final Submission Project</p>
    </div>

    </body>
    </html>
    """
    
    output_path = "FINAL_SUBMISSION_DASHBOARD.html"
    with open(output_path, "w", encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"Success! Dashboard created at: {os.path.abspath(output_path)}")

if __name__ == "__main__":
    create_integrated_dashboard()
