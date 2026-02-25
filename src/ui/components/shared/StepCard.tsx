import { useState, type ReactNode } from 'react';

interface Props {
  title: string;
  description: string;
  children: ReactNode;
  isActive?: boolean;
}

export function StepCard({ title, description, children, isActive = false }: Props) {
  const [descExpanded, setDescExpanded] = useState(false);

  return (
    <div className={`card${isActive ? ' active' : ''}`}>
      <div className="card-title">{title}</div>
      <div
        className={`card-description${descExpanded ? '' : ' collapsed'}`}
        onClick={() => setDescExpanded((prev) => !prev)}
        title={descExpanded ? 'Click to collapse' : 'Click to expand'}
      >
        {description}
      </div>
      <div className="card-content">{children}</div>
    </div>
  );
}
