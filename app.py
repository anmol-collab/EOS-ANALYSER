import os
from flask import Flask, request, jsonify # type: ignore
from flask_cors import CORS # type: ignore
from script import FuelDB, perform_analysis

# Get the absolute path of the directory where this script is located.
# This makes the server robust, regardless of where it's run from.
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Initialize the Flask application. The 'static_folder' is now an absolute path,
# ensuring that Flask can always find the 'index.html' file.
app = Flask(__name__, static_folder=BASE_DIR, static_url_path='')


# Enable Cross-Origin Resource Sharing (CORS) to allow the frontend
# to communicate with this backend server, which is crucial for web apps.
CORS(app)

# Create a single, shared instance of the FuelDB to load the fuel data only once
# when the server starts, which is efficient.
try:
    fuel_db = FuelDB()
except Exception as e:
    print(f"CRITICAL: Failed to initialize FuelDB. Error: {e}")
    # If the fuel database can't load, the server can't function.
    # In a real application, you might exit or have more robust error handling.
    fuel_db = None

@app.route('/')
def serve_index():
    """Serves the main index.html file using Flask's static file handler."""
    # This is the correct and most reliable way to serve the static index.html
    # file for a single-page application. It avoids the template system.
    return app.send_static_file('index.html')

@app.route('/get_fuels', methods=['GET'])
def get_fuels():
    """
    API endpoint to provide the list of available fuels to the frontend.
    This is called when the webpage first loads to populate the dropdown menus.
    """
    if not fuel_db:
        return jsonify({"error": "Fuel database not available"}), 500
    return jsonify(list(fuel_db.fuels.keys()))

@app.route('/analyze', methods=['POST'])
def analyze():
    """
    The main API endpoint for running the thermodynamic analysis.
    It receives configuration from the frontend, calls the core computation
    function from script.py, and returns the results as JSON.
    """
    if not fuel_db:
        return jsonify({"error": "Analysis cannot be performed, server not initialized correctly"}), 500
        
    try:
        # Get the JSON configuration sent by the frontend client
        config = request.get_json()
        
        # Perform the heavy computation using the validated logic in script.py
        results = perform_analysis(config, fuel_db)
        
        # Return the calculated data as a JSON response to the client
        return jsonify(results)
    except Exception as e:
        # Handle any unexpected errors during computation and report them back to the client.
        # This prevents the server from crashing.
        print(f"An error occurred during analysis: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    """
    Runs the Flask development server. To start the application,
    run 'python app.py' in your terminal.
    """
    # Note: debug=True is for development. It provides detailed error pages and auto-reloads.
    # For production, use a proper WSGI server like Gunicorn or Waitress.
    app.run(host='0.0.0.0', port=5000, debug=True)

