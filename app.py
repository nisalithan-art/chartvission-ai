from flask import Flask, request, render_template_string, send_from_directory
import os
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from google import genai
import json
import re
import time

app = Flask(__name__)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

OUTPUT_FOLDER = 'static'
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

MAX_RETRIES = 3  
RETRY_DELAY = 1  

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ChartVision.ai - AI Chart Analysis</title>
    <script src="https://cdn.jsdelivr.net/npm/@tailwindcss/browser@4"></script>
    <style>
        body { background-color: #0B0E11; color: #EAECEF; font-family: 'Inter', sans-serif; }
        .loading-container { display: none; }
    </style>
    <script>
        function showLoading() {
            document.getElementById('upload-form').style.display = 'none';
            document.getElementById('loading-container').style.display = 'block';
        }
    </script>
</head>
<body>
    <nav class="flex justify-between items-center px-8 py-4 border-b border-gray-800 bg-[#161A1E]">
        <div class="text-2xl font-bold text-emerald-400 tracking-wider">ChartVision<span class="text-white">.ai</span></div>
    </nav>

    <main class="max-w-4xl mx-auto mt-16 px-4 text-center">
        <h1 class="text-4xl md:text-5xl font-extrabold mb-4 bg-gradient-to-r from-emerald-400 to-teal-500 bg-clip-text text-transparent">
            Automate Your Chart Analysis with AI
        </h1>
        <p class="text-gray-400 text-lg mb-8 max-w-2xl mx-auto">
            Select your trading chart screenshot and click upload.
        </p>

        <div class="max-w-xl mx-auto bg-[#161A1E] p-8 rounded-xl border border-gray-800 shadow-xl mt-8">
            <div id="upload-form">
                <form action="/upload" method="POST" enctype="multipart/form-data" class="space-y-6" onsubmit="showLoading()">
                    <div class="border-2 border-dashed border-gray-700 rounded-lg p-8 hover:border-emerald-500 transition">
                        <label class="block text-sm font-medium text-gray-400 mb-4">Choose Chart Image:</label>
                        <input type="file" name="chart" accept="image/*" required class="block w-full text-sm text-gray-400 file:mr-4 file:py-2 file:px-4 file:rounded-md file:border-0 file:text-sm file:font-semibold file:bg-emerald-500 file:text-white hover:file:bg-emerald-600 cursor-pointer">
                    </div>
                    <button type="submit" class="w-full bg-emerald-500 hover:bg-emerald-600 text-white font-bold py-3 px-6 rounded-lg transition shadow-lg text-lg">
                        Upload & Analyze Chart 🚀
                    </button>
                </form>
            </div>

            <div id="loading-container" class="loading-container py-12 text-center">
                <svg class="animate-spin h-12 w-12 text-emerald-400 mx-auto mb-6" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                    <circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle>
                    <path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                </svg>
                <p class="text-xl font-semibold text-emerald-400 mb-2">Analyzing your chart...</p>
                <p class="text-gray-400">This may take up to 20-30 seconds, please don't refresh the page.</p>
            </div>
        </div>
    </main>
</body>
</html>
"""

RESULT_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Analysis Result - ChartVision.ai</title>
    <script src="https://cdn.jsdelivr.net/npm/@tailwindcss/browser@4"></script>
    <style>
        body { background-color: #0B0E11; color: #EAECEF; font-family: 'Inter', sans-serif; }
    </style>
</head>
<body>
    <nav class="flex justify-between items-center px-8 py-4 border-b border-gray-800 bg-[#161A1E]">
        <div class="text-2xl font-bold text-emerald-400 tracking-wider">ChartVision<span class="text-white">.ai</span></div>
    </nav>

    <main class="max-w-4xl mx-auto mt-12 px-4 text-center">
        <h1 class="text-3xl font-extrabold mb-2 text-emerald-400">Analysis Completed!</h1>
        <p class="text-gray-400 mb-8">AI has automatically generated the Support and Resistance levels below.</p>

        <div class="bg-[#161A1E] p-4 rounded-xl border border-gray-800 shadow-2xl max-w-3xl mx-auto overflow-hidden">
            <img src="/static/analyzed_output.jpg" alt="Analyzed Chart" class="w-full h-auto rounded-lg shadow-md mx-auto">
        </div>

        <div class="mt-8 mb-16">
            <a href="/" class="inline-block bg-gray-800 hover:bg-gray-700 text-white font-semibold py-3 px-8 rounded-lg transition border border-gray-700">
                ← Analyze Another Chart
            </a>
        </div>
    </main>
</body>
</html>
"""

ERROR_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Analysis Failed - ChartVision.ai</title>
    <script src="https://cdn.jsdelivr.net/npm/@tailwindcss/browser@4"></script>
    <style>
        body { background-color: #0B0E11; color: #EAECEF; font-family: 'Inter', sans-serif; }
    </style>
</head>
<body>
    <nav class="flex justify-between items-center px-8 py-4 border-b border-gray-800 bg-[#161A1E]">
        <div class="text-2xl font-bold text-emerald-400 tracking-wider">ChartVision<span class="text-white">.ai</span></div>
    </nav>

    <main class="max-w-4xl mx-auto mt-16 px-4 text-center">
        <svg class="w-20 h-20 text-rose-500 mx-auto mb-8" fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"></path></svg>
        <h1 class="text-4xl font-extrabold mb-4 text-rose-500">Analysis Failed</h1>
        <p class="text-xl text-gray-300 max-w-lg mx-auto mb-10">{{ error_message }}</p>
        
        <a href="/" class="bg-gray-800 hover:bg-gray-700 text-white font-semibold py-3 px-10 rounded-lg transition border border-gray-700 text-lg">
            ← Try Again
        </a>
    </main>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'chart' not in request.files:
        return render_template_string(ERROR_TEMPLATE, error_message='Backend Error: No file part named "chart" in request.'), 400
        
    file = request.files['chart']
    if file.filename == '':
        return render_template_string(ERROR_TEMPLATE, error_message='Backend Error: No file selected.'), 400

    try:
        input_path = 'uploaded_chart.jpg'
        file.save(input_path)

        client = genai.Client(api_key=GEMINI_API_KEY)
        
        with open(input_path, 'rb') as f:
            image_bytes = f.read()

        prompt = """
        Analyze this trading chart. 
        1. Identify the absolute maximum price visible on the Y-axis.
        2. Identify the absolute minimum price visible on the Y-axis.
        3. Identify 1 to 3 major Support price levels.
        4. Identify 1 to 3 major Resistance price levels.
        
        Respond ONLY with a valid JSON object in this exact format, do not include markdown or backticks:
        {
            "price_max": 0.09400,
            "price_min": 0.08400,
            "support_levels": [0.08525, 0.08610],
            "resistance_levels": [0.09175, 0.08850]
        }
        """

        response_text = None
        current_attempt = 1
        
        while current_attempt <= MAX_RETRIES:
            try:
                response = client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=[
                        genai.types.Part.from_bytes(data=image_bytes, mime_type='image/jpeg'),
                        prompt
                    ]
                )
                
                if response and response.text:
                    response_text = response.text
                    break

            except Exception as api_err:
                err_msg = str(api_err)
                is_transient_error = "503" in err_msg or "UNAVAILABLE" in err_msg or "Too Many Requests" in err_msg or "Quota" in err_msg or "429" in err_msg
                
                if is_transient_error and current_attempt < MAX_RETRIES:
                    current_attempt += 1
                    time.sleep(RETRY_DELAY)
                    continue
                else:
                    return render_template_string(ERROR_TEMPLATE, error_message='The AI Service is currently unavailable. Please try again in a few seconds.'), 503

        if response_text is None:
             return render_template_string(ERROR_TEMPLATE, error_message='The AI Service did not respond in time. Please try again.'), 500

        clean_text = re.sub(r'```json|```', '', response_text).strip()
        data = json.loads(clean_text)

        price_max = float(data['price_max'])
        price_min = float(data['price_min'])
        support_levels = [float(x) for x in data['support_levels']]
        resistance_levels = [float(x) for x in data['resistance_levels']]

        img = mpimg.imread(input_path)
        
        if len(img.shape) == 3:
            height, width, _ = img.shape
        else:
            height, width = img.shape

        dpi = 100
        fig, ax = plt.subplots(figsize=(width/dpi, height/dpi), dpi=dpi)
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        ax.imshow(img)

        def price_to_pixel(price):
            relative_pos = (price - price_min) / (price_max - price_min)
            return height - (relative_pos * height * 0.75 + height * 0.12)

        for sup in support_levels:
            y_pix = price_to_pixel(sup)
            if 0 <= y_pix <= height:
                ax.axhline(y=y_pix, color='g', linestyle='-', linewidth=2)
                ax.text(width * 0.02, y_pix - 10, f'Support: {sup}', color='g', fontsize=12, weight='bold')

        for res in resistance_levels:
            y_pix = price_to_pixel(res)
            if 0 <= y_pix <= height:
                ax.axhline(y=y_pix, color='r', linestyle='--', linewidth=2)
                ax.text(width * 0.02, y_pix - 10, f'Resistance: {res}', color='r', fontsize=12, weight='bold')

        plt.axis('off')
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)

        output_path = os.path.join(OUTPUT_FOLDER, 'analyzed_output.jpg')
        plt.savefig(output_path, pad_inches=0, dpi=dpi)
        plt.close(fig)

        return render_template_string(RESULT_TEMPLATE)
        
    except json.JSONDecodeError:
        return render_template_string(ERROR_TEMPLATE, error_message='The AI response was not received correctly. Please try a different chart or try again.'), 500
    except Exception as e:
        return render_template_string(ERROR_TEMPLATE, error_message='An internal error occurred while processing the image. Please try again.'), 500

if __name__ == '__main__':
    app.run(debug=True, port=5002)