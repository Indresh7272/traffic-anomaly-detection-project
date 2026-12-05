import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

const API_BASE = "http://127.0.0.1:8000";

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [videos, setVideos] = useState([]);
  const [incidents, setIncidents] = useState([]);
  const [status, setStatus] = useState("Ready");
  const [latestVideo, setLatestVideo] = useState(null);
  const [selectedVideo, setSelectedVideo] = useState(null);
  const [videoError, setVideoError] = useState("");

  async function refresh() {
    const [videoResponse, incidentResponse] = await Promise.all([
      fetch(`${API_BASE}/api/videos`),
      fetch(`${API_BASE}/api/incidents`),
    ]);
    const videoData = await videoResponse.json();
    const incidentData = await incidentResponse.json();
    const refreshedVideos = videoData.videos || [];
    setVideos(refreshedVideos);
    setIncidents(incidentData.incidents || []);
    setSelectedVideo((current) =>
      refreshedVideos.find((video) => video.id === current?.id) ||
      refreshedVideos[0] ||
      null
    );
  }

  useEffect(() => {
    refresh().catch(() => setStatus("API unavailable"));
  }, []);

  async function uploadVideo(event) {
    event.preventDefault();
    if (!selectedFile) {
      setStatus("Select a traffic video first.");
      return;
    }

    setStatus("Processing video on CPU...");
    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await fetch(`${API_BASE}/api/videos`, {
        method: "POST",
        body: formData,
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Upload failed");
      }
      setLatestVideo(data);
      setStatus(
        `Processed ${data.frame_count} frames at ${data.processing_fps.toFixed(2)} FPS`
      );
      await refresh();
    } catch (error) {
      setStatus(error.message);
    }
  }

  return (
    <main>
      <header>
        <div>
          <p className="eyebrow">CPU Research Prototype</p>
          <h1>Traffic Anomaly Monitor</h1>
        </div>
        <span className="status">{status}</span>
      </header>

      <section className="upload-panel">
        <form onSubmit={uploadVideo}>
          <input
            type="file"
            accept="video/mp4,video/avi,video/quicktime,video/x-matroska"
            onChange={(event) => setSelectedFile(event.target.files[0] || null)}
          />
          <button type="submit">Upload and process</button>
        </form>
      </section>

      {latestVideo && (
        <section className="grid">
          <article className="card">
            <h2>Annotated video</h2>
            <video
              key={`latest-${latestVideo.video_id}`}
              controls
              onError={() => setVideoError("Could not load this annotated video. Select a row below to retry.")}
              onLoadedData={() => setVideoError("")}
              src={`${API_BASE}/api/videos/${latestVideo.video_id}/annotated`}
            />
            {videoError && <p className="playback-error">{videoError}</p>}
          </article>

          <article className="card">
            <h2>Processing statistics</h2>
            <dl>
              <div><dt>Frames</dt><dd>{latestVideo.frame_count}</dd></div>
              <div><dt>FPS</dt><dd>{latestVideo.fps}</dd></div>
              <div><dt>Average latency</dt><dd>{latestVideo.average_inference_latency_ms.toFixed(2)} ms</dd></div>
              <div><dt>Processing FPS</dt><dd>{latestVideo.processing_fps.toFixed(2)}</dd></div>
              <div><dt>Maximum tracks/frame</dt><dd>{latestVideo.max_tracks_in_frame}</dd></div>
            </dl>
          </article>
        </section>
      )}

      {selectedVideo && (
        <section className="card">
          <h2>Selected annotated video</h2>
          <p>{selectedVideo.original_name}</p>
          <video
            key={`selected-${selectedVideo.id}`}
            controls
            onError={() => setVideoError("Could not load this annotated video. Try refreshing the page.")}
            onLoadedData={() => setVideoError("")}
            src={`${API_BASE}/api/videos/${selectedVideo.id}/annotated`}
          />
          {videoError && <p className="playback-error">{videoError}</p>}
          <a
            className="video-download"
            href={`${API_BASE}/api/videos/${selectedVideo.id}/annotated`}
            download
          >
            Download annotated video
          </a>
        </section>
      )}

      <section className="card">
        <h2>Incident reports</h2>
        {selectedVideo === null ? (
          <p className="empty">Select a processed video to view incidents.</p>
        ) : incidents.filter((incident) => incident.video_id === selectedVideo.id).length === 0 ? (
          <p className="empty">No anomaly incident recorded for this video.</p>
        ) : (
          <div className="incident-list">
            {incidents
              .filter((incident) => incident.video_id === selectedVideo.id)
              .map((incident) => (
                <article key={incident.id} className={incident.decision}>
                  <strong>
                    ANOMALY: {incident.known_label?.replaceAll("_", " ") || incident.decision.replaceAll("_", " ")}
                  </strong>
                  <p>{incident.explanation}</p>
                  <small>
                    Track {incident.track_id} | {incident.timestamp_seconds.toFixed(2)} seconds
                  </small>
                </article>
              ))}
          </div>
        )}
      </section>

      <section className="card">
        <h2>Processed videos</h2>
        {videos.length === 0 ? (
          <p className="empty">No videos have been processed.</p>
        ) : (
          <table>
            <thead>
              <tr><th>File</th><th>Frames</th><th>Resolution</th><th>Source</th></tr>
            </thead>
            <tbody>
              {videos.map((video) => (
                <tr
                  key={video.id}
                  className="video-row"
                  onClick={() => setSelectedVideo(video)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === " ") {
                      setSelectedVideo(video);
                    }
                  }}
                  tabIndex={0}
                  role="button"
                  aria-label={`View ${video.original_name}`}
                >
                  <td>{video.original_name}</td>
                  <td>{video.frame_count}</td>
                  <td>{video.width} x {video.height}</td>
                  <td>{video.source}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")).render(<App />);
