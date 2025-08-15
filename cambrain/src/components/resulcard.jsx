export default function ResultsCard({ predictions }) {
  return (
    <div className="bg-gray-800 p-6 rounded-lg shadow-md mt-6">
      <h3 className="text-lg font-semibold mb-2">Results:</h3>
      {predictions.length > 0 ? (
        <ul className="space-y-2">
          {predictions.map((p, idx) => (
            <li key={idx} className="bg-gray-700 p-2 rounded">
              {p.className} - <span className="text-blue-400">{(p.probability * 100).toFixed(2)}%</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="text-gray-400">No predictions yet.</p>
      )}
    </div>
  );
}
