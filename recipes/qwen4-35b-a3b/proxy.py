"""Least-loaded streaming proxy over identical vLLM servers.

Usage: proxy.py PORT BACKEND_URL...   Authentication is left to the backends.
"""
import sys

from aiohttp import ClientConnectorError, ClientSession, ClientTimeout, TCPConnector, web

HOP = {"connection", "keep-alive", "transfer-encoding", "host", "content-length",
       "upgrade", "te", "trailer"}
load = {}


async def handle(request):
    body = await request.read()
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
    tried = set()
    while len(tried) < len(load):
        backend = min((b for b in load if b not in tried), key=load.get)
        tried.add(backend)
        # Move to the back among equals, so idle traffic still rotates.
        load[backend] = load.pop(backend) + 1
        try:
            async with request.app["session"].request(
                request.method, backend + request.path_qs, data=body, headers=headers
            ) as upstream:
                response = web.StreamResponse(
                    status=upstream.status,
                    headers={k: v for k, v in upstream.headers.items() if k.lower() not in HOP})
                await response.prepare(request)
                async for chunk in upstream.content.iter_any():
                    await response.write(chunk)
                await response.write_eof()
                return response
        except ClientConnectorError:
            continue  # That server is down and never saw the request.
        finally:
            load[backend] -= 1
    return web.json_response({"error": {"message": "no vLLM server is reachable"}}, status=503)


async def session(app):
    async with ClientSession(timeout=ClientTimeout(total=None), connector=TCPConnector(limit=0),
                             auto_decompress=False) as client:
        app["session"] = client
        yield


def make_app(backends):
    load.clear()
    load.update(dict.fromkeys(backends, 0))
    app = web.Application(client_max_size=1 << 30)
    app.cleanup_ctx.append(session)
    app.router.add_route("*", "/{path:.*}", handle)
    return app


if __name__ == "__main__":
    web.run_app(make_app(sys.argv[2:]), host="0.0.0.0", port=int(sys.argv[1]),
                access_log=None, handler_cancellation=True, backlog=4096)
