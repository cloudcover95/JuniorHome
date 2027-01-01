// SPDX-License-Identifier: MIT
// GlobeView — JuniorHome local globe, SwiftUI rails.
// Consumes globe/1 payload (globe/globe.py node/layers).
// No MapKit, no tiles, no CoreLocation, no network:
// operator-local layers only, names never in payload.
// Empty payload renders empty, labelled. MIT, AS IS.
import SwiftUI

public struct GlobeNode: Codable, Identifiable {
    public var id: String { cell.map(String.init).joined(separator: "-") }
    public let cell: [Int]
    public let count: Int
    public let densityMilli: Int
    public let latE6: Int
    public let lonE6: Int
    public let xMilli: Int
    public let yMilli: Int
    public let zMilli: Int
    public let visible: Bool
    enum CodingKeys: String, CodingKey {
        case cell, count, visible
        case densityMilli = "density_milli"
        case latE6 = "lat_e6"
        case lonE6 = "lon_e6"
        case xMilli = "x_milli"
        case yMilli = "y_milli"
        case zMilli = "z_milli"
    }
}

public struct GlobePayload: Codable {
    public let schema: String
    public let total: Int
    public let cells: Int
    public let level: Int
    public let center: [Int]
    public let nodes: [GlobeNode]
    public let empty: Bool
    public static let emptyPayload = GlobePayload(
        schema: "globe/1", total: 0, cells: 0, level: 5,
        center: [0, 0], nodes: [], empty: true)
}

/// Layered payload: generic layer ids only. Display names
/// and place data stay in operator-local files, never here.
public struct GlobeLayers: Codable {
    public let schema: String
    public let layers: [String: GlobePayload]
    public let combined: GlobePayload
    public let layerIds: [String]
    enum CodingKeys: String, CodingKey {
        case schema, layers, combined
        case layerIds = "layer_ids"
    }
}

public struct GlobeView: View {
    public let payload: GlobePayload
    @State private var centerLonE6: Int
    public init(payload: GlobePayload) {
        self.payload = payload
        _centerLonE6 = State(initialValue: payload.center.count > 1 ? payload.center[1] : 0)
    }
    public var body: some View {
        VStack {
            Canvas { ctx, size in
                let r = min(size.width, size.height) / 2 - 8
                let c = CGPoint(x: size.width / 2, y: size.height / 2)
                ctx.stroke(Path(ellipseIn: CGRect(
                    x: c.x - r, y: c.y - r, width: 2 * r, height: 2 * r)),
                    with: .color(.secondary), lineWidth: 1)
                for n in payload.nodes where n.visible {
                    // Re-project longitude offset for drag rotation;
                    // payload milli x/y is the unrotated node truth.
                    let d = Double(n.lonE6 - centerLonE6) / 1e6 * .pi / 180
                    let la = Double(n.latE6) / 1e6 * .pi / 180
                    let x = cos(la) * sin(d), y = sin(la), z = cos(la) * cos(d)
                    guard z > 0 else { continue }
                    let rad = 2 + 10 * sqrt(Double(n.densityMilli) / 1000)
                    let p = CGPoint(x: c.x + r * x, y: c.y - r * y)
                    ctx.fill(Path(ellipseIn: CGRect(
                        x: p.x - rad, y: p.y - rad,
                        width: 2 * rad, height: 2 * rad)),
                        with: .color(.accentColor.opacity(0.55)))
                }
            }
            .gesture(DragGesture().onChanged { v in
                centerLonE6 -= Int(v.translation.width) * 100_000
                centerLonE6 = ((centerLonE6 + 180_000_000) % 360_000_000
                    + 360_000_000) % 360_000_000 - 180_000_000
            })
            Text(payload.empty
                 ? "empty — import a local layer export"
                 : "\(payload.total) places · \(payload.cells) cells · local only")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}

public struct GlobeLayersView: View {
    public let data: GlobeLayers
    @State private var enabled: Set<String>
    public init(data: GlobeLayers) {
        self.data = data
        _enabled = State(initialValue: Set(data.layerIds))
    }
    public var body: some View {
        VStack {
            GlobeView(payload: enabled.count == data.layerIds.count
                      ? data.combined
                      : (enabled.sorted().first.flatMap { data.layers[$0] }
                         ?? .emptyPayload))
            HStack {
                ForEach(data.layerIds, id: \.self) { id in
                    Toggle(id, isOn: Binding(
                        get: { enabled.contains(id) },
                        set: { on in
                            if on { enabled.insert(id) } else { enabled.remove(id) }
                        })).toggleStyle(.button)
                }
            }
        }
    }
}
