// SPDX-License-Identifier: MIT
// GlobePanelView — node x branch elements, rails x pipes.
// Consumes globe-ui/1 panel (globe/ui.py panel()).
// No MapKit, no tiles, no CoreLocation, no network:
// labels are counts/cell ids, names never in payload.
// Empty panel renders empty, labelled. MIT, AS IS.
import SwiftUI

public struct GlobeUIElement: Codable, Identifiable {
    public let id: String
    public let kind: String
    public let count: Int?
    public let label: String?
    public let state: String?
    public let selected: Bool?
    public let expanded: Bool?
    public let on: Bool?
    public let strand: String?
    public let pipe: String?
    public let scored: Int?
}

public struct GlobePanel: Codable {
    public let schema: String
    public let nodes: [GlobeUIElement]
    public let branches: [GlobeUIElement]
    public let rails: [GlobeUIElement]
    public let pipes: [GlobeUIElement]
    public let detail: GlobeUIElement?
}

public struct GlobePanelView: View {
    public let panel: GlobePanel
    public var onSelect: (String) -> Void = { _ in }
    public var onToggleRail: (String) -> Void = { _ in }
    public init(panel: GlobePanel) { self.panel = panel }
    public var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            // Rails: MCE strand toggles.
            HStack {
                ForEach(panel.rails) { rail in
                    Button(rail.strand ?? rail.id) {
                        onToggleRail(rail.strand ?? "")
                    }
                    .opacity(rail.on == true ? 1 : 0.4)
                }
            }
            // Pipes: etch chips, scored denominator shown.
            HStack {
                ForEach(panel.pipes) { pipe in
                    Text("\(pipe.pipe ?? pipe.id) \(pipe.scored ?? 0)")
                        .font(.caption.monospaced())
                }
            }
            if panel.nodes.isEmpty {
                Text("empty globe — no local places loaded")
                    .foregroundStyle(.secondary)
            }
            // Nodes: visible first, focus order is payload order.
            ForEach(panel.nodes.filter { $0.state == "visible" }) { node in
                Button(node.label ?? node.id) { onSelect(node.id) }
                    .fontWeight(node.selected == true ? .bold : .regular)
            }
            // Branches: parent aggregates, expandable rows.
            ForEach(panel.branches) { branch in
                Text("\(branch.id) count \(branch.count ?? 0)"
                     + (branch.expanded == true ? " ▾" : " ▸"))
                    .font(.caption.monospaced())
            }
            if let detail = panel.detail {
                Text("selected \(detail.label ?? detail.id)")
                    .font(.caption)
            }
        }
    }
}
