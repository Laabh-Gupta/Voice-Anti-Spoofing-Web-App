// src/App.js
import React, { useState } from 'react';
import { analyze, hosted } from './router';
import './App.css';

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);

  // Handle file selection
  const handleFileChange = (event) => {
    setSelectedFile(event.target.files[0]);
    setPrediction(null);
    setError(null);
  };

  // Submit audio to backend
  const handleSubmit = async (event) => {
    event.preventDefault();
    if (!selectedFile) {
      setError("Please select a file first.");
      return;
    }

    setIsLoading(true);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 180000);
    try {
      setPrediction(await analyze(selectedFile, controller.signal));
    } catch (err) {
      setError(err.name === 'AbortError' ? 'Analysis timed out. Please retry.' : err.message);
    } finally {
      clearTimeout(timer);
      setIsLoading(false);
    }
  };

  return (
    <div className="App">
      <header className="App-header">
        <h1>🎙️ Voice Anti-Spoofing System</h1>
        <p>Check a WAV, MP3 or FLAC speech recording of 1 to 180 seconds.</p>

        {hosted && <p>Processed on a public Hugging Face Space. Avoid sensitive recordings.</p>}
        <form onSubmit={handleSubmit}>
          <input type="file" disabled={isLoading} accept=".wav,.mp3,.flac" onChange={handleFileChange} />
          <button type="submit" disabled={isLoading}>
            {isLoading ? "Analyzing..." : "Classify Audio"}
          </button>
        </form>

        {/* Loading */}
        {isLoading && <p className="loading">Processing audio...</p>}

        {/* Error */}
        {error && <p className="error">❌ Error: {error}</p>}

        {/* API Error */}
        {prediction && prediction.error && (
          <p className="error">❌ Error: {prediction.error}</p>
        )}

        {/* SUCCESS RESULT */}
        {prediction && prediction.predicted_class && (
          <div className="result">
            <h2>Prediction Result</h2>
            <p>
              <strong>Filename:</strong> {prediction.filename}
            </p>
            {prediction.verdict === 'inconclusive' ? (
              <p>Inconclusive. {prediction.reason}</p>
            ) : (
              <p>AI signal: {Math.round(100 * (prediction.ai_score ??
                (['FAKE', 'AI'].includes(prediction.predicted_class.toUpperCase())
                  ? prediction.confidence : 1 - prediction.confidence)))}%</p>
            )}
            <p>{prediction.model} {prediction.coverage}</p>
            <p>Model scores cannot prove authorship or authenticity.</p>
          </div>
        )}
      </header>
    </div>
  );
}

export default App;
