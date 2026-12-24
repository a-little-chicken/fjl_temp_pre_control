window.__ModuleLoader__.load({
  id: 'dsh-plugin-fjl-retrain',
  factory: (require) => {
    const react = require('react');
    const h = react.createElement;

    const PANEL_ID = 'fjl-retrain';
    const DEFAULT_URL = 'http://192.168.173.208:8091/retrain/';
    const inject = ['slots'];

    /** 左侧栏「更多」菜单与面板图标（纯 SVG，零外部依赖）。 */
    function FjlRetrainIcon(props) {
      const size = (props && props.size) || 18;
      return h(
        'svg',
        {
          width: size,
          height: size,
          viewBox: '0 0 24 24',
          fill: 'none',
          stroke: 'currentColor',
          strokeWidth: 1.8,
          strokeLinecap: 'round',
          strokeLinejoin: 'round',
          'aria-hidden': true,
        },
        h('path', { d: 'M12 2c1.5 3.2 4 5.2 4 9a4 4 0 1 1-8 0c0-2.1 1-3.8 2-5.2' }),
        h('path', { d: 'M4 19h16' }),
        h('path', { d: 'M7 19v-2' }),
        h('path', { d: 'M12 19v-2' }),
        h('path', { d: 'M17 19v-2' })
      );
    }

    /** 嵌入式 APC 自动化运维工作台（通过 ?embed=dsh 自动隐藏冗余顶栏并适配容器高度）。 */
    function FjlRetrainPage() {
      const proto =
        typeof window !== 'undefined' && window.location && window.location.protocol === 'https:'
          ? 'https:'
          : 'http:';
      const targetUrl =
        typeof window !== 'undefined' && window.location && window.location.hostname
          ? `${proto}//${window.location.hostname}:8091/retrain/?embed=dsh`
          : `${DEFAULT_URL}?embed=dsh`;

      return h(
        'div',
        {
          style: {
            width: '100%',
            height: '100%',
            minHeight: 'calc(100dvh - 2px)',
            display: 'flex',
            flexDirection: 'column',
            background: '#111214',
            overflow: 'hidden',
          },
        },
        h('iframe', {
          src: targetUrl,
          title: 'APC 自动化运维',
          style: {
            flex: '1 1 auto',
            width: '100%',
            height: '100%',
            border: 'none',
            display: 'block',
            background: '#111214',
          },
        })
      );
    }

    function apply(ctx) {
      ctx.slots.inject('main', () =>
        ctx.slots.register({ name: 'main', key: PANEL_ID }, FjlRetrainPage)
      );
      ctx.slots.inject('sidebar.panellist', () =>
        ctx.slots.register(
          {
            name: 'sidebar.panellist',
            id: PANEL_ID,
            order: 40,
            label: () => 'APC 自动化运维',
          },
          FjlRetrainIcon
        )
      );
    }

    return {
      __esModule: true,
      inject,
      apply,
    };
  },
});
