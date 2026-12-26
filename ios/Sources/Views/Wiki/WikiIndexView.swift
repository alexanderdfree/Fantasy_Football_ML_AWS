import SwiftUI

/// Wiki sidebar → grouped doc list (pushes WikiDocView).
struct WikiIndexView: View {
    @State private var store = EndpointStore<[WikiIndexEntry]>()

    var body: some View {
        LoadStateView(state: store.state, retry: { Task { await store.load(.wikiIndex) } }) { entries in
            List {
                ForEach(grouped(entries), id: \.group) { section in
                    Section(section.group) {
                        ForEach(section.items) { item in
                            NavigationLink {
                                WikiDocView(slug: item.slug, title: item.name)
                            } label: {
                                Text(item.name).font(.subheadline)
                            }
                        }
                    }
                    .listRowBackground(FFColor.bgSecondary)
                }
            }
            .listStyle(.insetGrouped)
            .ffScreenBackground()
        }
        .navigationTitle("Docs")
        .navigationBarTitleDisplayMode(.inline)
        .task { await store.load(.wikiIndex) }
    }

    private func grouped(_ entries: [WikiIndexEntry]) -> [(group: String, items: [WikiIndexEntry])] {
        var order: [String] = []
        var map: [String: [WikiIndexEntry]] = [:]
        for entry in entries {
            if map[entry.group] == nil { order.append(entry.group) }
            map[entry.group, default: []].append(entry)
        }
        return order.map { ($0, map[$0] ?? []) }
    }
}
