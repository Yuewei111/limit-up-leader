import { useEffect, useState } from "react";

const cache = new Map<string, Promise<unknown>>();

export function load<T>(path: string): Promise<T> {
  if (!cache.has(path)) {
    const url = `${import.meta.env.BASE_URL}data/${path}`;
    cache.set(
      path,
      fetch(url).then((r) => {
        if (!r.ok) throw new Error(`${r.status} ${path}`);
        return r.json();
      }),
    );
  }
  return cache.get(path) as Promise<T>;
}

/** 读一个数据文件。返回 [数据, 错误];还在加载时两者都是 null。 */
export function useData<T>(path: string | null): [T | null, string | null] {
  const [state, setState] = useState<{ path: string | null; data: T | null; err: string | null }>({ path: null, data: null, err: null });
  useEffect(() => {
    if (!path) return;
    let alive = true;
    load<T>(path)
      .then((d) => alive && setState({ path, data: d, err: null }))
      .catch((e) => alive && setState({ path, data: null, err: String(e.message ?? e) }));
    return () => {
      alive = false;
    };
  }, [path]);
  // 路径变了但新数据还没到:先不显示旧数据,避免日期和内容对不上
  if (state.path !== path) return [null, null];
  return [state.data, state.err];
}
