import { useQuery } from "@tanstack/react-query"
import { api, getSection } from "./api"
import type { Overview } from "./types"

/** One shared poll: the ACTIVE strip and the overview page read the same feed. */
export function useOverview() {
  return useQuery({
    queryKey: ["overview", getSection()],
    queryFn: () => api.get<Overview>("/api/overview"),
    refetchInterval: (q) => ((q.state.data?.live.length ?? 0) > 0 ? 5_000 : 20_000),
    refetchIntervalInBackground: false,
  })
}
