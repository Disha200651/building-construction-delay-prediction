import { Navigate, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import Overview from "./pages/Overview";
import PredictSimulate from "./pages/PredictSimulate";
import BatchScoring from "./pages/BatchScoring";
import ModelInsights from "./pages/ModelInsights";

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/" element={<Overview />} />
        <Route path="/predict" element={<PredictSimulate />} />
        <Route path="/batch" element={<BatchScoring />} />
        <Route path="/insights" element={<ModelInsights />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  );
}
