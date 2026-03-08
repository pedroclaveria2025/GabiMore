declare namespace JSX {
    interface IntrinsicElements {
        'model-viewer': React.DetailedHTMLProps<React.HTMLAttributes<HTMLElement>, HTMLElement> & {
            src?: string;
            poster?: string;
            'camera-controls'?: boolean;
            'auto-rotate'?: boolean;
            'shadow-intensity'?: string;
            'tone-mapping'?: string;
            exposure?: string;
            'environment-image'?: string;
            loading?: string;
        };
    }
}