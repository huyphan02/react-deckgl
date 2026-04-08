import "./App.css";
import {DeckGLViewer} from "./deckgl-viewer";

function App() {
  return (
    <div className="app">
      <div className="viewer">
        <DeckGLViewer />
      </div>

      <div className="hud">
        <div className="hud-title">Stress test: 1000 devices</div>
        <div className="hud-sub">
          Icons: electricity / humidity / temperature SVGs • Drag to orbit •
          Scroll to zoom • Right-drag to pan
        </div>
        {/* {error ? (
          <div className="hud-error">
            Failed to load <code>/room.json</code>
            <div className="hud-error-detail">{error}</div>
          </div>
        ) : null} */}
      </div>
    </div>
  );
}

export default App;
